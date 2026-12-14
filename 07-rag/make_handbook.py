from pathlib import Path

sections = [
    "Vacation policy: New employees receive 18 days of paid vacation per year, "
    "increasing to 22 days after three years. Up to 5 unused days can be carried "
    "over into the next year. Vacation requests must be submitted at least two "
    "weeks in advance through the HR portal.",
    "Expense rules: Expenses under 150 dollars can be approved by your direct "
    "manager. Anything above 150 dollars needs written approval from finance. "
    "Receipts must be uploaded within 14 days. Meals during business travel are "
    "reimbursed up to 40 dollars per day.",
    "Remote work: Employees may work remotely up to three days a week. Working "
    "from another country requires approval from HR at least 30 days ahead, "
    "because of tax and legal rules. Core hours are 10:00 to 15:00 local time.",
    "Security incidents: Report any suspected security incident to the security "
    "desk within one hour, using the hotline or the security channel. Never "
    "forward suspicious emails; use the report button. Laptops must use disk "
    "encryption and lock the screen after five minutes.",
    "Equipment: New hires receive a laptop and a monitor. Requests to replace "
    "broken equipment go through the IT desk. Personal devices may be used for "
    "email only after enrolling in device management.",
    "Learning budget: Every employee has an annual learning budget of 800 "
    "dollars for courses, books and conferences. Unused budget does not roll "
    "over. Conference travel counts against the same budget unless the manager "
    "approves otherwise.",
    "Performance reviews: Reviews happen twice a year, in June and December. "
    "Each review includes a self-assessment, a manager assessment and agreed "
    "goals for the next six months. Promotion decisions are made once a year, "
    "after the December review.",
    "Office closures: The office is closed on public holidays and between "
    "December 25 and January 1. Support staff rotate for coverage during the "
    "closed period and receive extra paid days off.",
]

path = Path(__file__).parent / "handbook.md"
path.write_text("# Company Handbook\n\n" + "\n\n".join(sections), encoding="utf-8")
print(f"Wrote {path} ({path.stat().st_size} bytes)")