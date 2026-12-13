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
    (FIXTURES / "scanned.pdf").write_bytes(build_image_only())
    (FIXTURES / "large.pdf").write_bytes(build_large())
    (FIXTURES / "not_a_pdf.pdf").write_bytes(b"Hello, I am a text file wearing a .pdf extension.\n")
    (FIXTURES / "corrupted.pdf").write_bytes(b"%PDF-1.7\n1 0 obj << /Type /Catalog >> garbage \x00\x01\x02")
    (FIXTURES / "empty.pdf").write_bytes(b"")


if __name__ == "__main__":
    write_all()
    print("Wrote fixtures to", FIXTURES, "and sample to", SAMPLE)
