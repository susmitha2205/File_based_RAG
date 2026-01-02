#  File-based RAG System with Groq 

This project implements a **File-based Retrieval-Augmented Generation (RAG)** system with a **Flask Web UI**.  
Users can upload documents (PDF, DOCX, PPT, images, text), index them, and generate **test cases** or answers using a RAG pipeline powered by Groq-compatible LLMs.

---

##  Features

-  Upload multiple document types (PDF, DOCX, PPT, images, text)
-  Automatic document ingestion & indexing
-  Retrieval-Augmented Generation (RAG)
-  Test case generation from uploaded documents
-  Clean, interactive Flask-based Web UI
-  Re-indexing support when new files are uploaded

---

# Tools & Technologies Used

**Backend**

Python 3.10
Flask
Flask-CORS


**AI / ML**

Groq-compatible LLMs
Retrieval-Augmented Generation (RAG)
OCR using Tesseract
Document parsing

**Frontend**

HTML5
CSS3

# IDEs & Development Tools

Visual Studio Code (VS Code)
PowerShell (Windows)
Git & GitHub

##  Setup Instructions

**Clone the Repository**
git clone 
cd File_based_RAG https://github.com/susmitha2205/File_based_RAG.git

**Install Dependencies**
pip install -r requirements.txt

**How to Run the Application**
python web_app.py
Open in browser: http://localhost:5000
