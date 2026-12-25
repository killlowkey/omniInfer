from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
from collections.abc import Callable
from pathlib import Path

import httpx

from .engines import (
    Data,
    Registry,
    env_truthy,
    plugins_dir,
    validate_plugin_code,
    weights_dir,
)

PICKLE_WEIGHT_EXTS = {".pt", ".pth"}
MAX_WEIGHT_BYTES = 512 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


class ArtifactSyncer:
    """Pull-based artifact synchronizer keeping worker weights and plugins aligned with control plane."""

    def __init__(self) -> None:
        self.synced_version: int = 0
        self._lock = asyncio.Lock()

    async def sync_if_needed(
        self,
        target_version: int,
        *,
        client: httpx.AsyncClient,
        server_url: str,
        auth_header: str,
        registry: Registry,
        on_weight_changed: Callable[[Path], None],
        inspect_weight: Callable[[Path], Data],
        requested_weight: str | None = None,
        force: bool = False,
    ) -> Data:
        if not force and target_version <= self.synced_version:
            return {"synced": False, "version": self.synced_version}

        async with self._lock:
            if not force and target_version <= self.synced_version:
                return {"synced": False, "version": self.synced_version}

            headers = {"Authorization": auth_header}
            resp = await client.get(
                f"{server_url}/internal/artifacts/manifest",
                headers=headers,
                timeout=10.0,
            )
            resp.raise_for_status()
            manifest = resp.json()
            if not isinstance(manifest, dict):
                return {"synced": False, "version": self.synced_version}

            version = int(manifest.get("version") or target_version or 0)
            updated_weights: list[str] = []
            updated_plugins: list[str] = []
            inspected_requested: Data | None = None

            w_folder = await asyncio.to_thread(weights_dir)
            for item in manifest.get("weights") or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                expected_sha = str(item.get("sha256") or "").strip()
                if not name or "/" in name or "\\" in name or ".." in name:
                    continue
                ext = Path(name).suffix.lower()
                if ext in PICKLE_WEIGHT_EXTS and not env_truthy(
                    "OMNI_ALLOW_PICKLE_WEIGHTS", default=False
                ):
                    continue
                dest = w_folder / name
                needs_pull = not dest.is_file()
                if not needs_pull and expected_sha:
                    local_sha = await asyncio.to_thread(_sha256_file, dest)
                    needs_pull = local_sha != expected_sha
                if needs_pull:
                    await self._download_stream(
                        client,
                        f"{server_url}/internal/artifacts/weights/{name}",
                        headers,
                        dest,
                        max_bytes=MAX_WEIGHT_BYTES,
                    )
                    await asyncio.to_thread(on_weight_changed, dest)
                    updated_weights.append(name)
                if requested_weight and name == requested_weight and dest.is_file():
                    inspected_requested = await asyncio.to_thread(inspect_weight, dest)

            if env_truthy("OMNI_ALLOW_PLUGIN_EDIT", default=False):
                p_folder = await asyncio.to_thread(plugins_dir)
                p_folder.mkdir(parents=True, exist_ok=True)
                for item in manifest.get("plugins") or []:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or "").strip()
                    expected_sha = str(item.get("sha256") or "").strip()
                    if not name or "/" in name or "\\" in name or ".." in name:
                        continue
                    dest = p_folder / f"{name}.py"
                    needs_pull = not dest.is_file()
                    if not needs_pull and expected_sha:
                        local_sha = await asyncio.to_thread(_sha256_file, dest)
                        needs_pull = local_sha != expected_sha
                    if needs_pull:
                        pr = await client.get(
                            f"{server_url}/internal/artifacts/plugins/{name}",
                            headers=headers,
                            timeout=10.0,
                        )
                        if pr.is_success:
                            code = pr.text
                            try:
                                validate_plugin_code(name, code)
                                tmp = p_folder / f".{name}.{secrets.token_hex(4)}.part"
                                await asyncio.to_thread(tmp.write_text, code, "utf-8")
                                await asyncio.to_thread(tmp.replace, dest)
                                updated_plugins.append(name)
                            except Exception as exc:  # noqa: BLE001
                                logging.getLogger(__name__).warning(
                                    "skipped invalid synced plugin %s: %s", name, exc
                                )
                if updated_plugins:
                    await asyncio.to_thread(registry.reload)

            self.synced_version = max(self.synced_version, version)
            if updated_weights or updated_plugins:
                logging.getLogger(__name__).info(
                    "artifact sync completed",
                    extra={
                        "omni_fields": {
                            "version": self.synced_version,
                            "updated_weights": len(updated_weights),
                            "updated_plugins": len(updated_plugins),
                        }
                    },
                )
            result: Data = {
                "synced": True,
                "version": self.synced_version,
                "updated_weights": updated_weights,
                "updated_plugins": updated_plugins,
            }
            if inspected_requested is not None:
                result["weight"] = inspected_requested
            return result

    @staticmethod
    async def _download_stream(
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        dest: Path,
        *,
        max_bytes: int,
    ) -> None:
        tmp = dest.parent / f".{dest.name}.{secrets.token_hex(6)}.part"
        written = 0
        committed = False
        fh = await asyncio.to_thread(tmp.open, "wb")
        try:
            async with client.stream("GET", url, headers=headers, timeout=60.0) as r:
                r.raise_for_status()
                async for chunk in r.aiter_bytes(65536):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError("artifact exceeds size limit")
                    await asyncio.to_thread(fh.write, chunk)
            await asyncio.to_thread(fh.close)
            if written == 0:
                raise ValueError("empty artifact downloaded")
            await asyncio.to_thread(tmp.replace, dest)
            committed = True
        finally:
            if not fh.closed:
                await asyncio.shield(asyncio.to_thread(fh.close))
            if not committed:
                await asyncio.shield(asyncio.to_thread(tmp.unlink, missing_ok=True))
