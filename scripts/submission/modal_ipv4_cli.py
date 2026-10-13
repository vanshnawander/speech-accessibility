"""Run Modal CLI with IPv4 HTTP transfers on hosts with broken IPv6 routes.

This process-local workaround preserves TLS certificate verification. It does
not modify the installed SDK, network settings, or authentication credentials.
"""
import socket
import ssl

import certifi
from aiohttp import ClientSession, ClientTimeout, TCPConnector
import modal._utils.http_utils as http_utils


def ipv4_session(timeout):
    """Keep Modal's bundled trust roots and select only IPv4 transfer sockets."""
    connector = TCPConnector(ssl=ssl.create_default_context(cafile=certifi.where()),
                             family=socket.AF_INET)
    return ClientSession(connector=connector, timeout=ClientTimeout(
        total=timeout, sock_connect=30, sock_read=120))


if __name__ == '__main__':
    http_utils._http_client_with_tls = ipv4_session
    from modal.__main__ import main
    main()
