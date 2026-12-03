"""Create two FICTIONAL sample documents for a made-up college, so the app works out of the box.

Usage:  python scripts/make_sample_docs.py      # writes docs/*.pdf

Everything here is invented for demonstration ("Sample Institute of Technology").
To use Campus Copilot for a real college, replace docs/ with that college's documents.
"""

import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

DOCS = Path(__file__).resolve().parent.parent / "docs"
NOTE = "FICTIONAL SAMPLE DOCUMENT - Sample Institute of Technology - for demonstration only"

REGULATIONS = [
    ("1. Attendance",
     "1.1 A student must have a minimum of 75% attendance in each course to be eligible to write "
     "the end-semester examination of that course. "
     "1.2 A student with attendance between 65% and 75% may be allowed to write the examination "
     "on medical grounds, if a medical certificate is submitted to the Head of the Department "
     "within 7 days of returning to class. A condonation fee of Rs. 1,000 per course applies. "
     "1.3 A student with attendance below 65% in a course is detained in that course and must "
     "re-register for it when it is next offered. "
     "1.4 Attendance is updated on the student portal every Friday."),
    ("2. Examinations",
     "2.1 Each course is assessed through continuous internal evaluation (40 marks) and an "
     "end-semester examination (60 marks). "
     "2.2 Internal evaluation consists of two mid-semester tests of 15 marks each and assignments "
     "or quizzes worth 10 marks. "
     "2.3 The end-semester examination is 3 hours long. "
     "2.4 To pass a course a student must score at least 24 out of 60 in the end-semester "
     "examination and at least 40 out of 100 overall. "
     "2.5 Students must carry their college ID card to every examination. Electronic devices, "
     "including smart watches, are not allowed in the examination hall."),
    ("3. Grading and CGPA",
     "3.1 Letter grades and grade points: O (90-100) = 10, A+ (80-89) = 9, A (70-79) = 8, "
     "B+ (60-69) = 7, B (50-59) = 6, C (40-49) = 5, F (below 40) = 0. "
     "3.2 The SGPA of a semester is the credit-weighted average of the grade points of all courses "
     "registered in that semester: SGPA = sum(credits x grade points) / sum(credits). "
     "3.3 The CGPA is the credit-weighted average of the grade points of all courses registered "
     "from the first semester onwards. "
     "3.4 Percentage equivalent of CGPA = CGPA x 9.5. "
     "3.5 A student with a CGPA of 8.5 or above and no F grade at any time is awarded the degree "
     "with distinction."),
    ("4. Failing a course and supplementary examinations",
     "4.1 A student who gets an F grade may write the supplementary examination, held within "
     "6 weeks of the announcement of results. "
     "4.2 The registration fee for a supplementary examination is Rs. 500 per course. "
     "4.3 Internal marks are carried over to the supplementary examination. "
     "4.4 The highest grade a student can get in a supplementary examination is A. "
     "4.5 A student may request revaluation of an end-semester answer script within 5 working days "
     "of the results, on payment of Rs. 750 per course."),
    ("5. Credits and graduation",
     "5.1 The B.Tech programme is 4 years (8 semesters). A student must earn a minimum of "
     "160 credits to graduate. "
     "5.2 Of these, at least 20 credits must come from professional electives and at least "
     "6 credits from open electives. "
     "5.3 Every student must complete an internship of at least 6 weeks, worth 3 credits, "
     "before the start of the 8th semester. "
     "5.4 The maximum duration to complete the programme is 8 years from the year of admission. "
     "5.5 A student may register for a maximum of 26 credits in a regular semester."),
]

FEES_HOSTEL = [
    ("1. Fees",
     "1.1 The tuition fee for the B.Tech programme is Rs. 1,20,000 per year, paid in two equal "
     "instalments: the first by 15 July and the second by 15 December. "
     "1.2 A late fee of Rs. 100 per day is charged after the due date, up to a maximum of Rs. 5,000. "
     "1.3 Fees can be paid online through the student portal or by demand draft at the accounts "
     "office. "
     "1.4 Students with a family income below Rs. 3,00,000 per year can apply for a 50% fee "
     "concession scholarship before 31 August each year."),
    ("2. Hostel",
     "2.1 The hostel fee is Rs. 75,000 per year including food, payable by 15 July. "
     "2.2 Hostel gates close at 9:30 pm. Late entry requires prior written permission from the warden. "
     "2.3 Visitors are allowed only in the visitors' room, between 4 pm and 7 pm on weekends. "
     "2.4 Cooking appliances such as induction stoves and kettles are not allowed in rooms. "
     "2.5 A student leaving the hostel during the year gets a refund of the food charges for the "
     "remaining full months only; the room rent is not refunded."),
]


def write_pdf(path: Path, title: str, sections) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4
    for heading, body in sections:          # one section per page
        y = height - 50
        c.setFont("Helvetica-Oblique", 8)
        c.drawString(40, y, NOTE)
        y -= 30
        c.setFont("Helvetica-Bold", 13)
        c.drawString(40, y, title)
        y -= 28
        c.setFont("Helvetica-Bold", 11)
        c.drawString(40, y, heading)
        y -= 20
        c.setFont("Helvetica", 10)
        # put each numbered rule on its own lines
        rules = [r.strip() for r in body.replace(" " + heading[0] + ".", "\n" + heading[0] + ".").split("\n")]
        for rule in rules:
            for line in textwrap.wrap(rule, 95):
                c.drawString(40, y, line)
                y -= 14
            y -= 6
        c.showPage()
    c.save()


def main():
    DOCS.mkdir(exist_ok=True)
    write_pdf(DOCS / "academic-regulations.pdf", "Academic Regulations (B.Tech)", REGULATIONS)
    write_pdf(DOCS / "fees-and-hostel.pdf", "Fee and Hostel Rules", FEES_HOSTEL)
    print("Wrote", sorted(p.name for p in DOCS.glob("*.pdf")))


if __name__ == "__main__":
    main()
