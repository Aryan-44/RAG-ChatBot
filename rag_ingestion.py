"""Document and public web-page ingestion without a shared on-disk index."""
import csv
import io
import ipaddress
import socket
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from langchain_core.documents import Document

MAX_BYTES = 20 * 1024 * 1024
MAX_WEB_BYTES = 2 * 1024 * 1024
MAX_TEXT = 1_000_000


def load_document(name, content):
    """Extract supported documents directly from uploaded bytes."""
    if len(content) > MAX_BYTES:
        raise ValueError("File exceeds the 20 MB limit.")
    extension = Path(name).suffix.lower()
    stream = io.BytesIO(content)
    docs = []
    text_size = 0

    def add(text, **metadata):
        nonlocal text_size
        if text.strip():
            text_size += len(text)
            if text_size > MAX_TEXT:
                raise ValueError("Document contains too much text.")
            docs.append(Document(page_content=text, metadata={"file_name": name, **metadata}))

    if extension in (".docx", ".xlsx"):
        with zipfile.ZipFile(stream) as archive:
            if sum(item.file_size for item in archive.infolist()) > 100 * 1024 * 1024:
                raise ValueError("Expanded document exceeds the size limit.")
        stream.seek(0)

    if extension == ".pdf":
        from pypdf import PdfReader

        for page, pdf_page in enumerate(PdfReader(stream).pages):
            add(pdf_page.extract_text() or "", page=page)
    elif extension == ".docx":
        import docx2txt

        add(docx2txt.process(stream))
    elif extension == ".txt":
        add(content.decode("utf-8-sig"))
    elif extension == ".csv":
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        for row in reader:
            add("\n".join(f"{key}: {value}" for key, value in row.items()))
    elif extension == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            for sheet in workbook:
                for row in sheet.iter_rows(values_only=True):
                    values = " | ".join(str(value) if value is not None else "" for value in row)
                    if any(value is not None for value in row):
                        add(f"Sheet: {sheet.title}\n{values}", sheet=sheet.title)
        finally:
            workbook.close()
    else:
        raise ValueError("Unsupported file type.")

    return docs


def public_address(url):
    """Resolve only public HTTP(S) destinations before connecting."""
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a valid public HTTP or HTTPS URL.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not supported.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port != (443 if parsed.scheme == "https" else 80):
        raise ValueError("Only standard HTTP and HTTPS ports are supported.")
    host = parsed.hostname.encode("idna").decode("ascii")
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(address[4][0]) for address in addresses]
    if not ips or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in ips):
        raise ValueError("Only public internet addresses are supported.")
    # Prefer IPv4 where available, but also support public IPv6.
    ip = min(ips, key=lambda address: address.version)
    return parsed, host, port, str(ip)


def load_public_url(url):
    """Read a bounded public web page, validating every redirect."""
    import certifi
    import urllib3
    from bs4 import BeautifulSoup

    current = url.strip()
    for _ in range(6):
        parsed, host, port, ip = public_address(current)
        if parsed.scheme == "https":
            pool = urllib3.HTTPSConnectionPool(
                ip, port=port, server_hostname=host, assert_hostname=host,
                cert_reqs="CERT_REQUIRED", ca_certs=certifi.where(),
            )
        else:
            pool = urllib3.HTTPConnectionPool(ip, port=port)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        host_header = f"[{host}]" if ":" in host else host
        try:
            response = pool.request(
                "GET", path, headers={"Host": host_header, "User-Agent": "ARYAN-GPT/1.0"},
                timeout=urllib3.Timeout(connect=5, read=10),
                redirect=False, retries=False, preload_content=False,
            )
            try:
                if response.status in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location")
                    if not location:
                        raise ValueError("Web page returned an invalid redirect.")
                    current = urljoin(current, location)
                    continue
                if response.status != 200:
                    raise ValueError("The web page could not be loaded.")
                content_type = response.headers.get("Content-Type", "").split(";")[0].lower()
                if content_type not in ("text/html", "application/xhtml+xml", "text/plain"):
                    raise ValueError("The URL must point to a public HTML or text page.")
                content = response.read(MAX_WEB_BYTES + 1, decode_content=True)
                if len(content) > MAX_WEB_BYTES:
                    raise ValueError("The web page exceeds the size limit.")
            finally:
                response.close()
        finally:
            pool.close()

        if content_type == "text/plain":
            text = content.decode("utf-8", errors="replace")
        else:
            soup = BeautifulSoup(content, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
        if not text.strip():
            return []
        if len(text) > MAX_TEXT:
            raise ValueError("The web page contains too much text.")
        return [Document(page_content=text, metadata={"file_name": url, "source": current})]
    raise ValueError("The web page redirected too many times.")
