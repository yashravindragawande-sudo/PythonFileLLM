"""Generate sample resume files in PDF and DOCX formats for demo purposes."""

from pathlib import Path

RESUMES_DIR = Path(__file__).parent / "resumes"

SAMPLE_RESUMES = {
    "resume_john_doe.docx": """JOHN DOE
Software Engineer | john.doe@email.com | (555) 123-4567

SUMMARY
Experienced software engineer with 5+ years building web applications using Python, Django, and React.

EXPERIENCE
Senior Developer - TechCorp (2021-Present)
- Built REST APIs with Python and FastAPI
- Led migration to microservices architecture
- Mentored junior developers

Software Engineer - StartupXYZ (2019-2021)
- Developed full-stack features with Python and JavaScript
- Implemented CI/CD pipelines with GitHub Actions

SKILLS
Python, Django, FastAPI, React, PostgreSQL, Docker, AWS

EDUCATION
B.S. Computer Science - State University (2019)
""",
    "resume_sarah_williams.pdf": """SARAH WILLIAMS
Data Scientist | sarah.williams@email.com | (555) 234-5678

SUMMARY
Data scientist specializing in machine learning and statistical analysis with Python and R.

EXPERIENCE
Data Scientist - Analytics Inc (2020-Present)
- Built predictive models using scikit-learn and TensorFlow
- Created dashboards with Python and Tableau
- Reduced churn by 15% through ML-driven insights

Junior Analyst - DataWorks (2018-2020)
- Performed EDA and reporting in Python and SQL
- Automated data pipelines with Apache Airflow

SKILLS
Python, R, SQL, TensorFlow, scikit-learn, Pandas, Spark

EDUCATION
M.S. Data Science - Tech Institute (2018)
""",
}


def create_docx(filepath: Path, content: str) -> None:
    from docx import Document

    doc = Document()
    for line in content.split("\n"):
        doc.add_paragraph(line)
    doc.save(str(filepath))


def create_pdf(filepath: Path, content: str) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(filepath), pagesize=letter)
    width, height = letter
    y = height - 50
    for line in content.split("\n"):
        if y < 50:
            c.showPage()
            y = height - 50
        c.drawString(50, y, line[:100])
        y -= 14
    c.save()


def main() -> None:
    RESUMES_DIR.mkdir(exist_ok=True)

    docx_path = RESUMES_DIR / "resume_john_doe.docx"
    create_docx(docx_path, SAMPLE_RESUMES["resume_john_doe.docx"])
    print(f"Created {docx_path}")

    pdf_path = RESUMES_DIR / "resume_sarah_williams.pdf"
    create_pdf(pdf_path, SAMPLE_RESUMES["resume_sarah_williams.pdf"])
    print(f"Created {pdf_path}")


if __name__ == "__main__":
    main()
