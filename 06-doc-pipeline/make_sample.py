from pathlib import Path

facts = [
    "the team chose the name Harbor for the product",
    "the first prototype was built in March using a spreadsheet",
    "customer interviews found that most users wanted offline access",
    "the budget was raised from 20 to 35 thousand dollars",
    "a security review found two minor issues that were fixed",
    "the launch date moved from June to September",
    "the support team grew from two people to five",
    "the final version won an internal innovation award",
]
filler = "The group met regularly, reviewed progress, and wrote down what it learned. " * 8

sections = []
for number, fact in enumerate(facts, start=1):
    sections.append(f"## Section {number}\n\nIn this stage, {fact}. {filler}")

path = Path(__file__).parent / "sample.md"
path.write_text("\n\n".join(sections), encoding="utf-8")
print(f"Wrote {path} ({path.stat().st_size} bytes)")