"""Υπολογίζει τα αποτελέσματα από το συμπληρωμένο evaluation/private/evaluation.xlsx.

Γράφει το evaluation/EVALUATION.md μόνο με νούμερα, τίτλους ερωτήσεων/συνεδριάσεων
και τα σύντομα σχόλια/λόγους του αξιολογητή. Δεν αντιγράφει αποσπάσματα ή συνόψεις
(gated dataset).

Εκκίνηση (από τη ρίζα του project): python evaluation/compute_results.py
"""

import re
from collections import OrderedDict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
INPUT = HERE / "private" / "evaluation.xlsx"
OUTPUT = HERE / "EVALUATION.md"

RELEVANT = "Σχετικό; (1=ναι, 0=όχι)"
WHY_NOT = "Γιατί όχι σχετικό"
ACCURACY = "Ακρίβεια (1-5)"
COMPLETENESS = "Πληρότητα (1-5)"
INVENTED = "Επινοήσεις; (ναι/όχι)"
COMMENTS = "Σχόλια"
MAX_TEXT = 300  # σχόλια και λόγοι κόβονται, για να μη μπαίνουν μεγάλα κομμάτια κειμένου

# Ίδιες λίστες με το build_sheet.py (δεν το κάνουμε import, γιατί φορτώνει βαριές βιβλιοθήκες)
INITIAL_QUERIES = [
    "παιδική φτώχεια", "καθαριότητα", "ποδηλατόδρομος", "αδέσποτα ζώα",
    "ηλεκτροφωτισμός", "στέγαση", "προσβασιμότητα ΑμεΑ", "σχολικά κτίρια",
    "κυκλοφοριακό", "πάρκα και πράσινο",
]
INITIAL_MEETINGS = {"may29_2026", "mar16_2026", "feb16_2026", "feb26_2026", "may18_3_2026"}


def fmt(value, digits=2):
    return "–" if pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def ratio(count, total):
    """Μορφή «πλήθος/σύνολο · ποσοστό», π.χ. 84/100 · 84%."""
    if not total:
        return "–"
    return f"{count}/{total} · {round(100 * count / total)}%"


def short(text):
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT].rstrip() + "…"


def precision_block(title, groups):
    """Μέσο Precision@5 και συνολικό ποσοστό για ένα σύνολο ερωτήσεων."""
    judged = [g.dropna() for g in groups]
    judged = [g for g in judged if len(g)]
    if not judged:
        return f"- **{title}:** –"
    mean = sum(g.mean() for g in judged) / len(judged)
    relevant = int(sum(g.sum() for g in judged))
    total = sum(len(g) for g in judged)
    return (f"- **{title}:** μέσο Precision@5 = {fmt(mean)} "
            f"(σχετικά {ratio(relevant, total)}, σε {len(judged)} ερωτήσεις)")


def search_section(search):
    search[RELEVANT] = pd.to_numeric(search[RELEVANT], errors="coerce")
    lines = [
        "## Αναζήτηση (Precision@5)",
        "",
        "Precision@5 = πόσα από τα 5 πρώτα αποτελέσματα κρίθηκαν σχετικά. "
        "Τα κενά κελιά δεν μετρούν.",
        "",
        "| # | Ερώτηση | Ομάδα | Σχετικά | Precision@5 |",
        "|---|---|---|---|---|",
    ]
    groups = OrderedDict((q, g[RELEVANT]) for q, g in search.groupby("Ερώτηση", sort=False))
    for i, (query, values) in enumerate(groups.items(), start=1):
        judged = values.dropna()
        precision = judged.mean() if len(judged) else float("nan")
        group = "αρχική" if query in INITIAL_QUERIES else "νέα"
        lines.append(f"| {i} | {query} | {group} | {ratio(int(judged.sum()), len(judged))} "
                     f"| {fmt(precision)} |")

    initial = [v for q, v in groups.items() if q in INITIAL_QUERIES]
    new = [v for q, v in groups.items() if q not in INITIAL_QUERIES]
    lines += [
        "",
        precision_block("Σύνολο", list(groups.values())),
        precision_block(f"{len(initial)} αρχικές ερωτήσεις", initial),
        precision_block(f"{len(new)} νέες ερωτήσεις", new),
        "",
    ]
    lines += reasons_section(search)
    return lines


def normalize_reason(text):
    """Ενοποιεί μικροδιαφορές (κεφαλαία, κενά, τελικά σημεία στίξης) για την ομαδοποίηση."""
    return re.sub(r"[\s.,;·!]+$", "", " ".join(str(text).split())).lower()


def reasons_section(search):
    zeros = search[search[RELEVANT] == 0]
    reasons = zeros[WHY_NOT].dropna().astype(str).str.strip()
    reasons = reasons[reasons != ""]
    lines = ["### Γιατί κάποια αποτελέσματα δεν ήταν σχετικά", ""]
    if zeros.empty:
        return lines + ["Δεν υπάρχουν μη σχετικά αποτελέσματα.", ""]

    grouped = OrderedDict()
    for idx, reason in reasons.items():
        key = normalize_reason(reason)
        entry = grouped.setdefault(key, {"label": reason, "queries": []})
        entry["queries"].append(search.at[idx, "Ερώτηση"])
    lines += [
        f"Μη σχετικά αποτελέσματα: {len(zeros)} · με καταγεγραμμένο λόγο: "
        f"{ratio(len(reasons), len(zeros))}.",
        "",
        "| Λόγος | Πλήθος | Ερωτήσεις |",
        "|---|---|---|",
    ]
    for entry in sorted(grouped.values(), key=lambda e: -len(e["queries"])):
        queries = ", ".join(OrderedDict.fromkeys(entry["queries"]))
        lines.append(f"| {short(entry['label'])} | {ratio(len(entry['queries']), len(zeros))} "
                     f"| {queries} |")
    lines.append("")
    return lines


def summaries_section(summaries):
    for col in (ACCURACY, COMPLETENESS):
        summaries[col] = pd.to_numeric(summaries[col], errors="coerce")
    invented = summaries[INVENTED].fillna("").astype(str).str.strip().str.lower()
    n_yes = int(invented.isin({"ναι", "ναί", "yes", "1"}).sum())
    n_judged = int((invented != "").sum())

    lines = [
        "## Συνόψεις",
        "",
        "| # | Ημερομηνία | Συνεδρίαση | Ομάδα | Ακρίβεια | Πληρότητα | Επινοήσεις |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, ((_, row), flag) in enumerate(zip(summaries.iterrows(), invented), start=1):
        group = "αρχική" if row["meeting_id"] in INITIAL_MEETINGS else "νέα"
        lines.append(
            f"| {i} | {row['Ημερομηνία']} | {row['Όνομα συνεδρίασης']} | {group} | "
            f"{fmt(row[ACCURACY], 0)} | {fmt(row[COMPLETENESS], 0)} | {flag or '–'} |"
        )

    def score_line(label, col):
        values = summaries[col].dropna()
        high = int((values >= 4).sum())
        return (f"- **{label}:** {fmt(values.mean())} / 5 (σε {len(values)} συνόψεις· "
                f"βαθμός 4 ή 5: {ratio(high, len(values))})")

    lines += [
        "",
        score_line("Μέση ακρίβεια", ACCURACY),
        score_line("Μέση πληρότητα", COMPLETENESS),
        f"- **Συνόψεις με επινοήσεις:** {ratio(n_yes, n_judged)}",
        "",
        "### Σχόλια",
        "",
    ]
    comments = [
        (row["Ημερομηνία"], row["Όνομα συνεδρίασης"], short(row[COMMENTS]))
        for _, row in summaries.iterrows()
        if pd.notna(row[COMMENTS]) and str(row[COMMENTS]).strip()
    ]
    for date, name, comment in comments:
        lines.append(f"- **{date} ({name}):** {comment}")
    if not comments:
        lines.append("Δεν υπάρχουν σχόλια.")
    lines.append("")
    return lines


def sample_section(search, summaries):
    queries = list(OrderedDict.fromkeys(search["Ερώτηση"]))
    initial = [q for q in queries if q in INITIAL_QUERIES]
    new = [q for q in queries if q not in INITIAL_QUERIES]
    n_initial_meetings = int(summaries["meeting_id"].isin(INITIAL_MEETINGS).sum())
    months = sorted(pd.to_datetime(summaries["Ημερομηνία"]).dt.month.unique())
    return [
        "## Δείγμα",
        "",
        f"- **Αναζήτηση:** {len(queries)} ερωτήσεις × 5 πρώτα αποτελέσματα = "
        f"{len(search)} αποτελέσματα. Η αναζήτηση έτρεξε σε όλους τους δήμους, με το ίδιο "
        "μοντέλο και την ίδια λογική με την εφαρμογή.",
        f"  - {len(initial)} αρχικές ερωτήσεις (πρώτη αξιολόγηση): {', '.join(initial)}.",
        f"  - {len(new)} νέες ερωτήσεις (επέκταση): {', '.join(new)}.",
        "  - Οι ερωτήσεις επιλέχθηκαν ώστε να καλύπτουν συνηθισμένα θέματα δημοτικής "
        "πολιτικής (κοινωνική πολιτική, καθαριότητα και περιβάλλον, υποδομές, κυκλοφορία, "
        "οικονομικά, πολιτισμός, πολιτική προστασία).",
        f"- **Συνόψεις:** {len(summaries)} αυτόματες συνόψεις συνεδριάσεων της Αθήνας "
        f"({n_initial_meetings} από την πρώτη αξιολόγηση και "
        f"{len(summaries) - n_initial_meetings} από την επέκταση).",
        "  - Επιλέχθηκαν με ποικιλία: μικρές (2–11 θέματα), μεσαίες και μεγάλες (61–126 θέματα), "
        "Δημοτικό Συμβούλιο, ειδικές συνεδριάσεις (π.χ. λογοδοσίας) και συνεδριάσεις "
        f"επιτροπών, από όλους τους μήνες του dataset ({len(months)} μήνες), και αρκετές "
        "με ψήφους κατά.",
        "- Αξιολογητής: ένα μέλος της ομάδας. Το φύλλο με τα αποσπάσματα δεν δημοσιεύεται, "
        "γιατί προέρχεται από gated dataset.",
        "",
    ]


def main():
    search = pd.read_excel(INPUT, sheet_name="Αναζήτηση")
    summaries = pd.read_excel(INPUT, sheet_name="Συνόψεις")
    if WHY_NOT not in search:
        search[WHY_NOT] = None
    # Μόνο οι στήλες που χρειάζονται, για να μη διαρρεύσουν κείμενα στο αποτέλεσμα
    search = search[["Ερώτηση", RELEVANT, WHY_NOT]].copy()
    summaries["meeting_id"] = (summaries["Link στο OpenCouncil"].astype(str)
                               .str.rstrip("/").str.split("/").str[-1])
    summaries = summaries[["Ημερομηνία", "Όνομα συνεδρίασης", "meeting_id",
                           ACCURACY, COMPLETENESS, INVENTED, COMMENTS]].copy()

    lines = [
        "# Αξιολόγηση αναζήτησης και συνόψεων",
        "",
        "Χειροκίνητη αξιολόγηση σε δείγμα της σημασιολογικής αναζήτησης και των "
        "αυτόματων συνόψεων.",
        "",
    ]
    lines += sample_section(search, summaries)
    lines += search_section(search)
    lines += summaries_section(summaries)
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Αποθηκεύτηκε: {OUTPUT}")


if __name__ == "__main__":
    main()
