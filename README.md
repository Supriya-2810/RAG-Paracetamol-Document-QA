# 📄 Document Question Answering System using RAG

## 📌 Project Overview

This project implements a **Retrieval-Augmented Generation (RAG)** system to answer questions from a PDF document.
The system processes a document about **Paracetamol**, creates embeddings, stores them in a vector database, and retrieves the most relevant information to generate answers using a language model.

The application is built using **Python, LangChain, FAISS, HuggingFace models, and Streamlit**.

---

## 🎯 Objective

The goal of this project is to build a system that:

* Loads and processes PDF documents
* Splits the document into smaller chunks
* Converts text into embeddings
* Stores embeddings in a vector database (FAISS)
* Retrieves relevant chunks based on a query
* Generates answers using an LLM
* Displays results in a simple Streamlit interface

---

## ⚙️ Technologies Used

* **Python**
* **LangChain**
* **FAISS (Vector Database)**
* **HuggingFace Embeddings**
* **Flan-T5 Language Model**
* **Streamlit (UI)**
* **Sentence Transformers**

---

## 🏗️ System Architecture

The system follows the RAG pipeline:

PDF Document
↓
Document Chunking
↓
Text Embeddings
↓
Vector Database (FAISS)
↓
Retriever (Top-3 Relevant Chunks)
↓
LLM (Flan-T5)
↓
Generated Answer in Streamlit UI

---

## ✂️ Document Chunking

The document is split using **RecursiveCharacterTextSplitter**.

Parameters used:

* `chunk_size = 1000`
* `chunk_overlap = 200`

This ensures that:

* Each chunk contains enough context
* Important information is not lost between chunks

---

## 🔢 Embeddings

Embeddings are numerical vector representations of text.
This project uses the **all-MiniLM-L6-v2** model from HuggingFace to convert document chunks into vectors.

These vectors allow the system to perform **semantic search**, meaning it can find information based on meaning rather than exact keywords.

---

## 🔎 Retrieval Process

1. All document chunks are converted into embeddings.
2. The embeddings are stored in a **FAISS vector database**.
3. When a user asks a question, the query is converted into an embedding.
4. FAISS performs **similarity search** to retrieve the **top 3 most relevant chunks**.
5. These chunks are passed to the language model to generate the final answer.

---

## 💻 Streamlit Interface

The Streamlit application allows users to:

* Ask questions related to the document
* View the generated answer
* See the retrieved document chunks used as context

This provides transparency in how the answer was generated.

---

## ▶️ How to Run the Project

### 1️⃣ Clone the repository

```bash
git clone https://github.com/yourusername/RAG-Paracetamol-QA.git
cd RAG-Paracetamol-QA
```

### 2️⃣ Create virtual environment

```bash
python -m venv venv
```

Activate environment:

```bash
venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the application

```bash
streamlit run app.py
```

The app will open in your browser.

---

## 🧪 Example Questions

* What are the side effects of paracetamol?
* What happens in paracetamol overdose?
* Is paracetamol safe during pregnancy?

---

## 📂 Project Structure

```
RAG_Paracetamol_Project
│
├── app.py
├── paracetamol.pdf
├── requirements.txt
├── README.md
└── screenshots/
```

---

## 📊 Key Features

✔ PDF document ingestion
✔ Recursive text chunking
✔ HuggingFace embeddings
✔ FAISS vector database
✔ Top-k document retrieval
✔ Answer generation using LLM
✔ Interactive Streamlit interface

---

## 🚀 Future Improvements

* Multi-document upload
* Similarity score display
* Conversation memory
* Improved UI and visualization

---

## 👩‍💻 Author

Supriya Suryawanshi
Data Science / AI Project
