"""Download an image over HTTPS with DNS checks on the addresses used to connect."""

from __future__ import annotations

import socket
from ipaddress import IPv6Address, ip_address, ip_network

import aiohttp
from aiohttp.abc import AbstractResolver, ResolveResult
from aiohttp.resolver import ThreadedResolver
from yarl import URL

from sonakit.core.errors import CapabilityError, ImageTooLargeError
from sonakit.core.resources import CONNECT_TIMEOUT_SECONDS, IO_IDLE_SECONDS

_IPV6_GLOBAL_UNICAST = ip_network("2000::/3")
_IPV6_SPECIAL = (
    ip_network("2001::/32"),
    ip_network("2002::/16"),
    ip_network("3fff::/20"),
)
# Cover special-use ranges that older supported Python versions may report as global.
_IPV4_SPECIAL = (ip_network("192.0.0.0/24"), ip_network("192.88.99.0/24"))


class _DestinationRejected(OSError):
    pass


def _public_address(value: str) -> bool:
    address = ip_address(value)
    if isinstance(address, IPv6Address):
        if address.scope_id is not None:
            return False
        if address.ipv4_mapped is not None:
            return _public_address(str(address.ipv4_mapped))
        if address not in _IPV6_GLOBAL_UNICAST or any(
            address in subnet for subnet in _IPV6_SPECIAL
        ):
            return False
    elif any(address in subnet for subnet in _IPV4_SPECIAL):
        return False
    return address.is_global and not address.is_multicast and not address.is_reserved


class PublicResolver(AbstractResolver):
    """Return validated address records directly to aiohttp's connector."""

    def __init__(self) -> None:
        self._resolver = ThreadedResolver()

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_UNSPEC
    ) -> list[ResolveResult]:
        addresses = await self._resolver.resolve(host, port, family)
        if not addresses or any(not _public_address(record["host"]) for record in addresses):
            raise _DestinationRejected("Destination must resolve to public addresses.")
        return addresses

    async def close(self) -> None:
        await self._resolver.close()


def validate_url(value: str) -> URL:
    try:
        if any(
            character.isspace() or ord(character) < 32 or character == "\\" for character in value
        ):
            raise ValueError("Invalid URL characters")
        url = URL(value, encoded=True)
        hostname = url.raw_host
        if (
            url.scheme != "https"
            or not hostname
            or url.port != 443
            or url.raw_user is not None
            or url.raw_password is not None
            or url.fragment
            or value.endswith("#")
        ):
            raise ValueError("Expected a direct HTTPS URL")
        if "%" in hostname:
            raise ValueError("Invalid hostname")
        if not hostname.isascii():
            url = url.with_host(hostname)
            hostname = url.raw_host
        name = hostname.rstrip(".").lower()
        try:
            literal = ip_address(name)
        except ValueError:
            literal = None
        if literal is None and (":" in name or name.replace(".", "").isdigit()):
            raise ValueError("Invalid IP literal")
        if literal is not None and not _public_address(str(literal)):
            raise _DestinationRejected("Destination must be public.")
        return url
    except _DestinationRejected:
        raise CapabilityError(
            "image_url_forbidden", "The image URL destination is forbidden.", 400
        ) from None
    except (ValueError, UnicodeError):
        raise CapabilityError(
            "invalid_image_url", "Supply a direct HTTPS URL without credentials or a fragment.", 400
        ) from None


async def fetch_image(url: URL, maximum: int, timeout: float) -> bytes:
    resolver = PublicResolver()
    try:
        connector = aiohttp.TCPConnector(
            resolver=resolver, use_dns_cache=False, force_close=True, limit=1
        )
        async with (
            aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(
                    total=timeout,
                    sock_connect=min(CONNECT_TIMEOUT_SECONDS, timeout),
                    sock_read=min(IO_IDLE_SECONDS, timeout),
                    ceil_threshold=60,
                ),
                trust_env=False,
                cookie_jar=aiohttp.DummyCookieJar(),
                auto_decompress=False,
                read_bufsize=32 * 1024,
                headers={
                    "Accept": "image/*, application/octet-stream",
                    "Accept-Encoding": "identity",
                },
            ) as client,
            client.get(url, allow_redirects=False) as response,
        ):
            if response.status != 200:
                raise CapabilityError(
                    "image_url_fetch_failed",
                    "The image URL must respond directly with HTTP 200.",
                    502,
                )
            encoding = response.headers.get("Content-Encoding", "identity").lower().strip()
            if encoding != "identity":
                raise CapabilityError(
                    "image_url_fetch_failed", "The image server returned an encoded response.", 502
                )
            if response.content_length is not None and response.content_length > maximum:
                raise ImageTooLargeError("The remote image exceeds the file size limit.")
            data = bytearray()
            async for chunk in response.content.iter_chunked(32 * 1024):
                if len(data) + len(chunk) > maximum:
                    raise ImageTooLargeError("The remote image exceeds the file size limit.")
                data.extend(chunk)
            return bytes(data)
    except TimeoutError:
        raise CapabilityError("image_url_timeout", "The image download timed out.", 504) from None
    except aiohttp.ClientConnectorError as exc:
        if isinstance(exc.os_error, _DestinationRejected):
            raise CapabilityError(
                "image_url_forbidden", "The image URL destination is forbidden.", 400
            ) from None
        raise CapabilityError(
            "image_url_fetch_failed", "Could not connect to the image URL.", 502
        ) from None
    except (aiohttp.ClientError, OSError, UnicodeError):
        raise CapabilityError(
            "image_url_fetch_failed", "Could not read the image URL.", 502
        ) from None
    finally:
        await resolver.close()
