"""Generate the PDFs used by the tests (and the bundled sample document).

Run:  python -m tests.make_pdfs   (writes into tests/fixtures/ and sample/)
"""
from __future__ import annotations

import io
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
SAMPLE = ROOT.parent / "sample"

# A fictional handbook with facts the tests can ask about. Page breaks are
# explicit so page-number citations can be checked.
HANDBOOK_PAGES = [
    (
        "Northwind Solar Customer Handbook",
        [
            "Northwind Solar is a residential solar installer founded in 2011 in Tucson, Arizona. "
            "The company was started by Maria Okafor, who still serves as chief executive officer. "
            "Northwind has completed more than 18,000 rooftop installations across Arizona, New Mexico and Nevada.",
            "This handbook explains how installation works, what our warranties cover, how billing and "
            "refunds are handled, and how to reach our support team. Please keep it with your system documents.",
            "Our mission is to make clean energy simple. Every project is designed by an in-house engineer, "
            "installed by our own certified crews and monitored remotely for the life of the system.",
        ],
    ),
    (
        "Installation Process",
        [
            "Installation begins with a free site survey. A surveyor measures the roof, inspects the rafters "
            "and checks the electrical panel. The survey usually takes about two hours.",
            "After the survey, our engineers produce a permit-ready design within five business days. "
            "Permitting times depend on the city, but most permits are approved within three to six weeks.",
            "On installation day a crew of four arrives at 8 a.m. A typical 7 kW system is mounted, wired and "
            "inspected in a single day. The utility then performs its own interconnection inspection before "
            "the system may be switched on.",
            "Customers must not operate the system before receiving written Permission to Operate from the utility.",
        ],
    ),
    (
        "Warranties",
        [
            "Solar panels are covered by a 25-year product and performance warranty. Panels are guaranteed to "
            "produce at least 85 percent of their rated output at the end of year 25.",
            "Inverters carry a 12-year manufacturer warranty, which Northwind extends to 20 years at no extra cost "
            "for systems registered within 30 days of activation.",
            "Home batteries are covered for 10 years or 4,000 full charge cycles, whichever comes first. "
            "Roof penetrations are covered by a 10-year workmanship and leak warranty.",
            "Warranty claims are submitted through the customer portal. A technician visit is scheduled within "
            "seven business days of an approved claim.",
        ],
    ),
    (
        "Billing, Refunds and Support",
        [
            "A deposit of 500 dollars is due when the contract is signed. The remaining balance is invoiced in two "
            "parts: 50 percent when permits are approved and the rest after the utility grants Permission to Operate.",
            "Customers may cancel within 45 days of signing the contract for a full refund of the deposit. "
            "After 45 days, the deposit is refunded only if the city rejects the permit application. "
            "Approved refunds are returned to the original payment method within 10 business days.",
            "The support team is available Monday to Friday from 7 a.m. to 6 p.m. Mountain Time by phone at "
            "1-800-555-0142 or by email at care@northwind-solar.example. Emergency shutdown support is available "
            "24 hours a day.",
        ],
    ),
]


def build_handbook() -> bytes:
    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    story = []
    for i, (title, paras) in enumerate(HANDBOOK_PAGES):
        story.append(Paragraph(title, styles["Heading1"]))
        for p in paras:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 8))
        if i < len(HANDBOOK_PAGES) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(buf, pagesize=A4, title="Northwind Solar Customer Handbook").build(story)
    return buf.getvalue()


# A fictional CV (person and achievements are invented). Laid out like a typical
# resume: role headings without full stops, bullet lines, "Label: a, b, c" skill
# lists, and one section whose bullets end up in a single PDF text block.
CV_NAME = "Arjun Mehta"
CV_EXPERIENCE = [
    ("Schneider Electric | Senior Data Engineer | Bangalore, India | March 2020 to Present", [
        "Led the migration of the EcoStruxure energy analytics pipeline from on-premise Hadoop to "
        "Azure Databricks, cutting nightly batch runtime by 62%",
        "Built a predictive maintenance model for medium-voltage switchgear that reduced unplanned "
        "outages by 18% across 40 customer sites",
        "Designed real-time ingestion of 2 million smart meter readings per hour using Apache Kafka "
        "and Spark Structured Streaming",
        "Mentored a team of six engineers and introduced code reviews and CI/CD with GitHub Actions",
    ]),
    ("Siemens Healthineers | Data Analyst | Pune, India | July 2017 to February 2020", [
        "Analysed service logs from 3,000 MRI and CT scanners to forecast spare-part demand, "
        "lowering inventory costs by 11%",
        "Created Power BI dashboards used by 120 field service managers across South Asia",
        "Automated monthly quality reports with Python and SQL, saving 30 analyst hours per month",
    ]),
    ("Infosys | Software Engineer | Mysore, India | August 2015 to June 2017", [
        "Developed Java and Spring Boot microservices for a retail banking client in the United Kingdom",
        "Wrote integration tests that raised automated test coverage from 45% to 80%",
    ]),
]
CV_PROJECTS = [
    "GridSense: an open-source Python library for anomaly detection in smart meter data, built with "
    "PyTorch; it has more than 1,200 stars on GitHub",
    "Carbon Ledger: a web dashboard that tracks Scope 2 emissions for 300 commercial buildings, built "
    "with FastAPI, PostgreSQL and React",
]
CV_ACHIEVEMENTS = [
    "Received the Schneider Electric Innovation Award in 2022 for the switchgear predictive maintenance programme",
    "Speaker at PyData Bangalore 2023 on streaming analytics for energy grids",
    "Ranked in the top 2% of the Kaggle Energy Forecasting competition in 2019",
]
CV_SKILLS = [
    "Programming languages: Python, SQL, Scala, Java",
    "Data engineering: Apache Spark, Apache Kafka, Airflow, Azure Databricks, Snowflake",
    "Machine learning: scikit-learn, PyTorch, time-series forecasting, anomaly detection",
    "Cloud platforms: Microsoft Azure (certified Azure Data Engineer Associate), AWS S3 and Lambda",
    "Visualisation: Power BI, Tableau",
]
CV_EDUCATION = [
    "M.Tech in Computer Science, Indian Institute of Technology Madras, 2015",
    "B.E. in Electrical Engineering, PSG College of Technology, Coimbatore, 2013",
]


def build_cv() -> bytes:
    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    body, h2, h3 = styles["BodyText"], styles["Heading2"], styles["Heading4"]
    story = [
        Paragraph(CV_NAME, styles["Title"]),
        Paragraph("Senior Data Engineer | arjun.mehta@example.com | Bangalore, India", body),
        Paragraph("Professional Summary", h2),
        Paragraph("Data engineer with more than 8 years of experience building energy and healthcare "
                  "analytics platforms. Specialises in streaming data pipelines, predictive maintenance "
                  "and cloud data platforms on Microsoft Azure.", body),
        Paragraph("Professional Experience", h2),
    ]
    for heading, bullets in CV_EXPERIENCE:
        story.append(Paragraph(heading, h3))
        for b in bullets:
            story.append(Paragraph(b, body, bulletText="\u2022"))
    story.append(PageBreak())
    story.append(Paragraph("Projects", h2))
    # One paragraph with inline bullets: extracted as a single text block.
    story.append(Paragraph("<br/>".join(f"\u2022 {p}" for p in CV_PROJECTS), body))
    story.append(Paragraph("Achievements", h2))
    for a in CV_ACHIEVEMENTS:
        story.append(Paragraph(a, body, bulletText="\u2022"))
    story.append(Paragraph("Technical Skills", h2))
    for sk in CV_SKILLS:
        story.append(Paragraph(sk, body))
    story.append(Paragraph("Education", h2))
    for e in CV_EDUCATION:
        story.append(Paragraph(e, body))
    SimpleDocTemplate(buf, pagesize=A4, title=f"{CV_NAME} CV").build(story)
    return buf.getvalue()


def build_blank() -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.showPage()
    c.showPage()
    c.save()
    return buf.getvalue()


def build_image_only() -> bytes:
    """Simulates a scanned page: only an image, no text layer."""
    from PIL import Image, ImageDraw
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    img = Image.new("RGB", (800, 1000), "white")
    d = ImageDraw.Draw(img)
    for y in range(80, 900, 40):
        d.rectangle([60, y, 740, y + 14], fill=(40, 40, 40))  # looks like lines of text
    ibuf = io.BytesIO()
    img.save(ibuf, format="PNG")
    ibuf.seek(0)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.drawImage(ImageReader(ibuf), 40, 60, width=515, height=720)
    c.showPage()
    c.save()
    return buf.getvalue()


def build_large(pages: int = 300) -> bytes:
    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    story = []
    for i in range(pages):
        story.append(Paragraph(f"Section {i + 1}", styles["Heading2"]))
        for j in range(4):
            story.append(Paragraph(
                f"Record {i + 1}.{j + 1}: the reference code for this section is RC-{(i + 1) * 7 + j:05d}. "
                "This paragraph is filler text used to test how the application handles long documents "
                "with many pages and many chunks without running out of memory or timing out.",
                styles["BodyText"]))
        story.append(PageBreak())
    SimpleDocTemplate(buf, pagesize=A4).build(story)
    return buf.getvalue()


def write_all() -> None:
    FIXTURES.mkdir(exist_ok=True)
    SAMPLE.mkdir(exist_ok=True)
    handbook = build_handbook()
    (FIXTURES / "handbook.pdf").write_bytes(handbook)
    (SAMPLE / "northwind-solar-handbook.pdf").write_bytes(handbook)
    (FIXTURES / "blank.pdf").write_bytes(build_blank())
    (FIXTURES / "cv.pdf").write_bytes(build_cv())
    (FIXTURES / "scanned.pdf").write_bytes(build_image_only())
    (FIXTURES / "large.pdf").write_bytes(build_large())
    (FIXTURES / "not_a_pdf.pdf").write_bytes(b"Hello, I am a text file wearing a .pdf extension.\n")
    (FIXTURES / "corrupted.pdf").write_bytes(b"%PDF-1.7\n1 0 obj << /Type /Catalog >> garbage \x00\x01\x02")
    (FIXTURES / "empty.pdf").write_bytes(b"")


if __name__ == "__main__":
    write_all()
    print("Wrote fixtures to", FIXTURES, "and sample to", SAMPLE)
