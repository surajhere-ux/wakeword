"""LAN address discovery, QR codes, and self-signed TLS.

Browsers only expose ``getUserMedia`` in a *secure context*. ``localhost``
counts; ``http://192.168.1.20:8765`` does not. So a phone on the same Wi-Fi
cannot record through a plain HTTP LAN server -- Chrome and Safari will refuse
without even showing a permission prompt.

The fix is to serve HTTPS with a locally generated certificate. The browser
shows a one-time "not private" warning that you click through, and the
microphone works from then on.
"""

from __future__ import annotations

import base64
import io
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

from utils.logger import get_logger

logger = get_logger("sharing.net")


def lan_ip() -> str:
    """Best guess at this machine's address on the local network."""
    try:
        # No packets are sent; this just asks the OS which interface it would use.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            return sock.getsockname()[0]
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


def all_lan_ips() -> list[str]:
    """Every IPv4 address this host answers on, most likely first."""
    primary = lan_ip()
    found = {primary}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except Exception:
        pass
    ordered = [primary] + sorted(a for a in found if a != primary)
    return [a for a in ordered if not a.startswith("169.254.")]


def server_urls(port: int, https: bool = False) -> dict:
    scheme = "https" if https else "http"
    addresses = all_lan_ips()
    return {
        "scheme": scheme,
        "port": port,
        "local": f"{scheme}://localhost:{port}",
        "lan": f"{scheme}://{addresses[0]}:{port}",
        "all": [f"{scheme}://{a}:{port}" for a in addresses],
        "secure_context": https,
        "microphone_warning": None if https else (
            "Phone browsers block microphone access over plain http on a LAN "
            "address. Turn on HTTPS in Settings to record from a phone."
        ),
    }


def qr_data_uri(url: str, box_size: int = 8) -> str | None:
    """A scannable QR for ``url``, as a PNG data URI."""
    try:
        import qrcode
    except ImportError:
        logger.warning("qrcode is not installed; no QR will be shown")
        return None

    qr = qrcode.QRCode(box_size=box_size, border=2)
    qr.add_data(url)
    qr.make(fit=True)

    buffer = io.BytesIO()
    qr.make_image(fill_color="black", back_color="white").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def qr_ascii(url: str, ascii_only: bool = False) -> str:
    """Terminal-drawable QR, for the collector's console window.

    ``qrcode.print_ascii`` draws with half-block glyphs, which a Windows
    console running the legacy cp1252 code page cannot encode -- printing it
    there raises ``UnicodeEncodeError`` and killed the packaged collector
    before it served a single request. ``ascii_only`` falls back to two-space
    blocks, which scan just as well and are pure ASCII.
    """
    try:
        import qrcode
    except ImportError:
        return ""

    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)

    if not ascii_only:
        out = io.StringIO()
        qr.print_ascii(out=out, invert=True)
        return out.getvalue()

    # One module -> two characters wide, so the code stays roughly square.
    lines = []
    for row in qr.get_matrix():
        lines.append("".join("  " if cell else "##" for cell in row))
    return "\n".join(lines)


def console_supports_unicode(stream=None) -> bool:
    """Whether block-drawing characters can be written to ``stream`` safely."""
    import sys

    stream = stream or sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        "█▀▄".encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def prepare_console() -> bool:
    """Make the current console as Unicode-capable as it can be.

    Returns whether block characters are safe to print afterwards. Called by
    the collector, which runs in whatever console a contributor's machine
    happens to give it.
    """
    import sys

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    return console_supports_unicode()


def ensure_certificate(cert_dir: str | Path = "certs", hosts: list[str] | None = None) -> tuple[str, str]:
    """Create (once) and return a self-signed certificate for this machine.

    Regenerated automatically if the set of local IP addresses changes, so the
    certificate keeps matching whatever address the phone connects to.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    cert_dir = Path(cert_dir)
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "server.crt"
    key_path = cert_dir / "server.key"
    fingerprint_path = cert_dir / "hosts.txt"

    hosts = hosts or all_lan_ips()
    signature = ",".join(sorted(hosts))

    if cert_path.exists() and key_path.exists():
        previous = fingerprint_path.read_text(encoding="utf-8") if fingerprint_path.exists() else ""
        if previous == signature:
            return str(cert_path), str(key_path)
        logger.info("Local addresses changed; regenerating the certificate")

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "pepper-collector"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Pepper Wake Word"),
    ])

    alt_names: list[x509.GeneralName] = [x509.DNSName("localhost")]
    for host in hosts:
        try:
            import ipaddress

            alt_names.append(x509.IPAddress(ipaddress.ip_address(host)))
        except ValueError:
            alt_names.append(x509.DNSName(host))

    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    fingerprint_path.write_text(signature, encoding="utf-8")

    logger.info("Self-signed certificate written to %s (hosts: %s)", cert_path, signature)
    return str(cert_path), str(key_path)
