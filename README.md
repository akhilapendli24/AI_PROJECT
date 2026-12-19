# ConceptBridge AI – AI-Powered PDF Learning Assistant

## 1. Project Overview

ConceptBridge AI is an AI-powered learning assistant developed using Python and Streamlit. It helps students understand educational documents and study materials through Artificial Intelligence.

Users can upload PDF documents, ask questions related to the uploaded content, generate summaries, understand difficult concepts, and prepare for examinations.

The application uses Google's Gemini API to provide intelligent and context-aware responses.

## 2. Objectives

- To make learning easier and faster.
- To understand complex topics using AI.
- To extract useful information from PDF documents.
- To generate simple and understandable summaries.
- To help students prepare for examinations.
- To provide an interactive AI-powered learning experience.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| Google Gemini API | AI-powered responses |
| PyPDF | PDF text extraction |
| SQLite | Store application data |
| Python-dotenv | Manage environment variables |

## 4. Project Features

### PDF Upload
Upload educational PDF documents and extract their text.

### AI Question Answering
Ask questions about uploaded study materials and receive AI-generated answers.

### PDF Summarization
Generate easy-to-understand summaries of lengthy PDF documents.

### Concept Explanation
Understand difficult concepts through simple explanations and examples.

### Important Questions
Generate important questions from uploaded study materials.

### MCQ Generation
Generate multiple-choice questions for practice and examination preparation.

### Chat History
Store and retrieve previous conversations where supported by the application.

## 5. Project Folder Structure

```text
AI_Project/
│
├── app.py
├── config.py
├── pdf_processor.py
├── ai_engine.py
├── database.py
├── utils.py
│
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
├── uploads/
│
└── venv/
```

## 6. Installation and Setup

### Step 1: Install Python

Install Python 3.11 or a compatible supported version.

Verify installation:

```bash
python --version
```

### Step 2: Create Project Folder

```bash
mkdir AI_Project
cd AI_Project
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

For Windows CMD:

```bash
venv\Scripts\activate
```

### Step 5: Install Required Libraries

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

## 7. API Configuration

This project requires a Google Gemini API key.

1. Obtain an API key through Google AI Studio.
2. Create a `.env` file in the main project directory.
3. Add your API key:

```env
GEMINI_API_KEY=your_api_key_here
```

**Important:** Never upload your actual `.env` file or API key to GitHub.

## 8. Run the Application

Open the terminal in your project directory.

Activate the virtual environment:

```bash
venv\Scripts\activate
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your web browser.

## 9. Expected Output

The application provides an interactive learning platform where students can:

- Upload PDF study materials.
- Ask questions about document content.
- Receive AI-powered explanations.
- Generate document summaries.
- Prepare important questions.
- Practice with MCQs.

## 10. Advantages

- Easy-to-use interface.
- Saves time while studying.
- Makes complex topics easier to understand.
- Supports interactive learning.
- Helps students prepare for examinations.

## 11. Future Enhancements

- Voice-based question answering.
- Support for additional document formats.
- Multilingual explanations.
- Personalized learning recommendations.
- Improved document search using vector databases.
- User authentication and profile management.

## 12. Author

**Project Name:** ConceptBridge AI

**Project Domain:** Artificial Intelligence and Machine Learning

**Development Technologies:** Python, Streamlit, Google Gemini API and SQLite.

## 13. License

This project is developed for educational and academic purposes.