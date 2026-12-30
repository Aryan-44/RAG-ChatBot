import io
import os
import unittest
import zipfile
from unittest.mock import Mock, patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_community.vectorstores import FAISS
from openpyxl import Workbook
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

from rag_ingestion import load_document, load_public_url, public_address


class IngestionTests(unittest.TestCase):
    def test_text(self):
        self.assertEqual(load_document("example.TXT", b"Hello, RAG")[0].page_content, "Hello, RAG")

    def test_csv(self):
        self.assertIn("name: Aryan", load_document("sample.csv", b"name,project\nAryan,RAG\n")[0].page_content)

    def test_xlsx(self):
        workbook = Workbook()
        workbook.active.append(["Name", "Project"])
        workbook.active.append(["Aryan", "RAG"])
        stream = io.BytesIO()
        workbook.save(stream)
        docs = load_document("sample.xlsx", stream.getvalue())
        self.assertTrue(any("Aryan | RAG" in doc.page_content for doc in docs))

    def test_docx(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(
                "word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>Hello DOCX</w:t></w:r></w:p></w:body></w:document>',
            )
        self.assertIn("Hello DOCX", load_document("sample.docx", stream.getvalue())[0].page_content)

    def test_blank_pdf(self):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        stream = io.BytesIO()
        writer.write(stream)
        self.assertEqual(load_document("blank.pdf", stream.getvalue()), [])

    def test_private_url_blocked(self):
        for url in ("http://127.0.0.1", "http://169.254.169.254", "http://[::1]", "file:///etc/passwd"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    public_address(url)

    def test_public_html_and_redirect_validation(self):
        response = Mock(status=200, headers={"Content-Type": "text/html"})
        response.read.return_value = b"<html><script>ignored</script><p>Hello website</p></html>"
        with patch("rag_ingestion.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            with patch("urllib3.HTTPSConnectionPool") as pool:
                pool.return_value.request.return_value = response
                docs = load_public_url("https://example.com/")
                self.assertEqual(docs[0].page_content, "Hello website")
                self.assertEqual(pool.call_args.args[0], "93.184.216.34")
                self.assertEqual(pool.call_args.kwargs["assert_hostname"], "example.com")
        redirect = Mock(status=302, headers={"Location": "http://127.0.0.1/"})
        with patch("rag_ingestion.socket.getaddrinfo", side_effect=[
            [(2, 1, 6, "", ("93.184.216.34", 443))],
            [(2, 1, 6, "", ("127.0.0.1", 80))],
        ]):
            with patch("urllib3.HTTPSConnectionPool") as pool:
                pool.return_value.request.return_value = redirect
                with self.assertRaises(ValueError):
                    load_public_url("https://example.com/")

    def test_index_isolation(self):
        embedding = DeterministicFakeEmbedding(size=16)
        first = FAISS.from_documents(load_document("one.txt", b"first person's data"), embedding)
        second = FAISS.from_documents(load_document("two.txt", b"second person's data"), embedding)
        self.assertEqual(first.similarity_search("data", k=5)[0].metadata["file_name"], "one.txt")
        self.assertEqual(second.similarity_search("data", k=5)[0].metadata["file_name"], "two.txt")


class AppTests(unittest.TestCase):
    def test_missing_key_renders_ui(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "groq-api-key": "", "groq_api_key": ""}):
            app = AppTest.from_file("../main.py").run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, "ARYAN GPT")
            self.assertTrue(app.chat_input[0].disabled)

    def test_general_chat_with_mock_model(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-only-not-a-real-key"}):
            with patch("langchain_groq.ChatGroq", return_value=FakeListChatModel(responses=["Mock AI response"])):
                app = AppTest.from_file("../main.py").run(timeout=30)
                self.assertFalse(app.exception)
                app.chat_input[0].set_value("Hello").run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state.messages[-1]["content"], "Mock AI response")

    def test_document_chat_with_mock_model(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-only-rag-key"}):
            with patch("langchain_groq.ChatGroq", return_value=FakeListChatModel(responses=["Document-based answer"])):
                app = AppTest.from_file("../main.py").run(timeout=30)
                app.session_state.vector_store = FAISS.from_documents(
                    load_document("project.txt", b"Project name is ARYAN GPT."),
                    DeterministicFakeEmbedding(size=16),
                )
                app.chat_input[0].set_value("Summarize the document").run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state.messages[-1]["content"], "Document-based answer")
                self.assertEqual(app.subheader[0].value, "Sources")


if __name__ == "__main__":
    unittest.main()
