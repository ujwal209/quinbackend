"""Extract article text from a public HTTPS source returned by search."""
import http.client
import ipaddress
import socket
from urllib.parse import urlsplit



def extract_article(url: str) -> str | None:
    address = urlsplit(url)
    if address.scheme != "https" or not address.hostname or address.username or address.password:
        return None
    if address.port not in (None, 443):
        return None
    destinations = {record[4][0] for record in socket.getaddrinfo(
        address.hostname, 443, type=socket.SOCK_STREAM
    )}
    if not destinations or any(not ipaddress.ip_address(ip).is_global for ip in destinations):
        return None

    # Connect to the validated address while retaining the hostname for TLS verification.
    connection = http.client.HTTPSConnection(address.hostname, timeout=4)
    ip = sorted(destinations, key=lambda item: (":" in item, item))[0]
    connection._create_connection = lambda _addr, *args: socket.create_connection((ip, 443), *args)
    try:
        target = address.path or "/"
        if address.query:
            target += "?" + address.query
        connection.request("GET", target, headers={"User-Agent": "QuinStudy/1.0", "Accept": "text/html"})
        response = connection.getresponse()
        if response.status != 200 or "text/html" not in response.getheader("Content-Type", ""):
            return None
        html = response.read(1_000_000)
    finally:
        connection.close()
    import trafilatura

    return trafilatura.extract(html, url=url, favor_precision=True)
