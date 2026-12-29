"""A minimal PDF writer, used to make sample manuals and test fixtures.

Writing PDFs is not what this project does, so pulling in a PDF generation
library for a handful of fixture pages was not worth it. This emits the
smallest structure pypdf can extract text from: one Helvetica font, one
content stream per page, and a correct cross-reference table.

It also generates the sample PDF manual under data/manuals. To rebuild it:

    uv run python -m tests.pdf_fixtures
"""

import io
from pathlib import Path

#: Where the generated sample manual is written.
SAMPLE_PDF = Path("data/manuals/impact-wrench-iw450.pdf")

_FIRST_BASELINE_Y = 760
_LEFT_MARGIN_X = 56


def _escape(text: str) -> str:
    """Escape the three characters that are special inside a PDF string."""
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf(pages: list[list[str]]) -> bytes:
    """Return a PDF holding one text line per string, grouped into pages."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    content_ids: list[int] = []
    for lines in pages:
        operators = [
            "BT",
            "/F1 11 Tf",
            "14 TL",
            f"{_LEFT_MARGIN_X} {_FIRST_BASELINE_Y} Td",
        ]
        for line in lines:
            operators.append(f"({_escape(line)}) Tj")
            operators.append("T*")
        operators.append("ET")
        stream = "\n".join(operators).encode("latin-1")
        content_ids.append(
            add(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        )

    # The page objects must point at their parent, so its object number is
    # worked out before the pages are written.
    pages_id = len(objects) + len(pages) + 1
    page_ids = [
        add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
            % (pages_id, font_id, content_id)
        )
        for content_id in content_ids
    ]

    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    written_pages_id = add(
        b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(page_ids), kids)
    )
    if written_pages_id != pages_id:
        raise AssertionError(
            f"page tree landed at object {written_pages_id}, not {pages_id}"
        )
    catalog_id = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))

    xref_at = out.tell()
    out.write(b"xref\n0 %d\n" % (len(objects) + 1))
    out.write(b"0000000000 65535 f \n")
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(
        b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, catalog_id, xref_at)
    )
    return out.getvalue()


#: The sample manual's text, one list per page. Fictional product.
SAMPLE_PAGES: list[list[str]] = [
    [
        "Haldane IW-450 Impact Wrench",
        "",
        "Fictional product. Sample data for this project only.",
        "It describes no real tool.",
        "",
        "SPECIFICATIONS",
        "",
        "Drive size is 1/2 inch square with a friction ring.",
        "Maximum fastening torque is 450 Nm and maximum",
        "breakaway torque is 680 Nm. The motor runs at 2300 rpm",
        "with no load and delivers 2900 impacts per minute.",
        "The tool weighs 2.1 kg without a battery.",
        "",
        "The IW-450 takes Haldane PowerCore 18 V packs. It does",
        "not accept the 12 V packs used by the DX series.",
    ],
    [
        "SAFETY",
        "",
        "Remove the battery pack before changing a socket.",
        "",
        "Use impact sockets only. Chrome hand sockets shatter",
        "under impact and throw fragments.",
        "",
        "Do not use the IW-450 to set a final torque figure.",
        "An impact wrench cannot hold a torque specification.",
        "Run the fastener down with the wrench, then set the",
        "final figure with a calibrated torque wrench.",
        "",
        "Keep the friction ring in place. Without it a socket",
        "can leave the anvil at speed.",
    ],
    [
        "MAINTENANCE",
        "",
        "Grease the anvil every 100 hours of use. Use lithium",
        "complex grease; do not use copper grease, which packs",
        "into the hammer mechanism.",
        "",
        "Inspect the friction ring every 25 hours and replace it",
        "when a socket can be pulled off by hand.",
        "",
        "TROUBLESHOOTING",
        "",
        "Torque has dropped but the motor sounds normal. The",
        "hammer mechanism is dry. Grease the anvil.",
        "",
        "The socket will not come off the anvil. The friction",
        "ring has swollen from heat. Let the tool cool, then",
        "lever the socket off with a flat bar and replace the ring.",
    ],
]


def write_sample_manual(destination: Path = SAMPLE_PDF) -> Path:
    """Write the sample PDF manual and return where it went."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(build_pdf(SAMPLE_PAGES))
    return destination


if __name__ == "__main__":
    print(f"wrote {write_sample_manual()}")
