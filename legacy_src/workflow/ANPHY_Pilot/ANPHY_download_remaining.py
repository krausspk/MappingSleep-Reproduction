"""Sequential ANPHY downloader. Python 3.9+, standard library only.

Run without arguments to download; --list checks existing files without downloads.
Completed archives are checked against OSF SHA-256 hashes. Interrupted downloads
are discarded, never resumed. The archives are not extracted automatically.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager

API = "https://api.osf.io/v2/nodes/r26fh/files/osfstorage/?page[size]=100"
PATTERN = re.compile(r"EPCTL(\d+)(?:-[\w-]+)?\.zip", re.IGNORECASE)
CHUNK = 1024 * 1024


def open_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ANPHY-Sequential-Downloader/1.0"})
    return urllib.request.urlopen(request, timeout=60)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


@contextmanager
def single_instance(root):
    # OS locks are released even after a forced termination; no stale PID lock.
    handle = (root / "anphy_downloader.lock").open("a+b")
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError("Ein Download-Programm verwendet dieses Verzeichnis bereits.")
    try:
        yield
    finally:
        handle.close()


def discover():
    files = []
    url = API
    while url:
        with open_url(url) as response:
            page = json.load(response)
        for item in page["data"]:
            attr = item["attributes"]
            name = attr["name"]
            if PATTERN.fullmatch(name):
                digest = attr.get("extra", {}).get("hashes", {}).get("sha256")
                if not digest or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                    raise RuntimeError("OSF liefert keine SHA-256-Pruefsumme fuer " + name)
                files.append({"name": name, "size": int(attr["size"]),
                              "sha256": digest.lower(), "url": item["links"]["download"]})
        url = page.get("links", {}).get("next")
    if not files:
        raise RuntimeError("OSF liefert keine ANPHY-Archive; es wurde nichts heruntergeladen.")
    return sorted(files, key=lambda f: (int(PATTERN.fullmatch(f["name"]).group(1)), f["name"]))


def fingerprint(path, item):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": item["sha256"]}


def complete(root, item, cache):
    path = root / item["name"]
    if not path.exists():
        return False
    if path.stat().st_size != item["size"]:
        raise RuntimeError("Vorhandenes Archiv hat eine unerwartete Groesse: " + str(path)
                           + ". Bitte separat pruefen oder verschieben; es wird nicht ueberschrieben.")
    stamp = fingerprint(path, item)
    if cache.get(item["name"]) == stamp:
        return True
    print("Pruefe vorhandenes Archiv: " + item["name"], flush=True)
    digest = hashlib.sha256()
    done = 0
    last = 0.0
    with path.open("rb") as stream:
        while True:
            block = stream.read(CHUNK * 8)
            if not block:
                break
            digest.update(block)
            done += len(block)
            now = time.monotonic()
            if now - last >= 1:
                print("\r  SHA-256-Pruefung: {:.1f}%".format(100 * done / item["size"]),
                      end="", flush=True)
                last = now
    print("\r  SHA-256-Pruefung: 100.0%", flush=True)
    if digest.hexdigest() != item["sha256"]:
        raise RuntimeError("Pruefsumme stimmt nicht: " + str(path)
                           + ". Bitte separat pruefen oder verschieben; es wird nicht ueberschrieben.")
    cache[item["name"]] = stamp
    save_json(root / "anphy_verified_downloads.json", cache)
    return True


def download_once(root, item, opener=open_url):
    destination = root / item["name"]
    partial = root / (item["name"] + ".download-part")
    partial.unlink(missing_ok=True)
    done = 0
    digest = hashlib.sha256()
    start = time.monotonic()
    last = 0.0
    try:
        if shutil.disk_usage(root).free < item["size"] + 256 * CHUNK:
            raise RuntimeError("Zu wenig freier Speicher fuer " + item["name"])
        with opener(item["url"]) as response, partial.open("wb") as stream:
            length = response.headers.get("Content-Length")
            if length and int(length) != item["size"]:
                raise RuntimeError("OSF-Dateigroesse hat sich geaendert. Programm neu starten.")
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                done += len(block)
                if done > item["size"]:
                    raise RuntimeError("OSF liefert mehr Daten als angekuendigt.")
                stream.write(block)
                digest.update(block)
                now = time.monotonic()
                if now - last >= 1 or done == item["size"]:
                    rate = done / max(now - start, 0.001) / CHUNK
                    print("\r  {}: {:5.1f}%  {:.0f}/{:.0f} MiB  {:.1f} MiB/s    ".format(
                        item["name"], 100 * done / item["size"], done / CHUNK,
                        item["size"] / CHUNK, rate), end="", flush=True)
                    last = now
            stream.flush()
            os.fsync(stream.fileno())
        if done != item["size"]:
            raise OSError("Download vorzeitig beendet ({}/{} Bytes).".format(done, item["size"]))
        if digest.hexdigest() != item["sha256"]:
            raise RuntimeError("SHA-256 stimmt nicht; der Download wurde verworfen.")
        if destination.exists():
            raise RuntimeError("Zieldatei existiert inzwischen: " + str(destination))
        partial.replace(destination)
        print("\n  Vollstaendig heruntergeladen und SHA-256 bestaetigt.", flush=True)
    finally:
        partial.unlink(missing_ok=True)


def run(root, list_only=False):
    root.mkdir(parents=True, exist_ok=True)
    print("ANPHY - Download-Verzeichnis: " + str(root), flush=True)
    with single_instance(root):
        for partial in root.glob("*.zip.download-part"):
            if PATTERN.fullmatch(partial.name.removesuffix(".download-part")):
                print("Verwerfe unvollstaendigen Download: " + partial.name, flush=True)
                partial.unlink()
        print("Lese die aktuelle Dateiliste von OSF ...", flush=True)
        files = discover()
        cache_path = root / "anphy_verified_downloads.json"
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(cache, dict):
                cache = {}
        except (OSError, ValueError):
            cache = {}
        missing = []
        for item in files:
            if complete(root, item, cache):
                print("Bereits vollstaendig: " + item["name"], flush=True)
            else:
                missing.append(item)
        total_bytes = sum(f["size"] for f in missing)
        print("{} Archive verfuegbar; {} bereits vorhanden; {} fehlen ({:.1f} GiB).".format(
            len(files), len(files) - len(missing), len(missing), total_bytes / 1024**3), flush=True)
        if list_only:
            for item in missing:
                print("Noch fehlend: {} ({:.2f} GiB)".format(item["name"], item["size"] / 1024**3))
            return
        for number, item in enumerate(missing, 1):
            print("\n[{}/{} fehlenden Archiven] Lade {}".format(number, len(missing), item["name"]), flush=True)
            for attempt in range(1, 4):
                try:
                    download_once(root, item)
                    break
                except (OSError, urllib.error.URLError) as error:
                    print("\nDownloadfehler: {}".format(error), flush=True)
                    if attempt == 3:
                        raise
                    print("Neuer Versuch von Anfang an in 15 Sekunden ({}/3).".format(attempt + 1), flush=True)
                    time.sleep(15)
            cache[item["name"]] = fingerprint(root / item["name"], item)
            save_json(cache_path, cache)
        print("\nAlle verfuegbaren ANPHY-Archive sind vollstaendig vorhanden.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Nur vorhandene Archive pruefen und fehlende auflisten")
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        run(args.directory.resolve(), args.list)
        return 0
    except KeyboardInterrupt:
        print("\nAbgebrochen. Unvollstaendiger Download verworfen; Neustart beginnt ihn von vorne.", flush=True)
        return 130
    except Exception as error:
        print("\nGestoppt: {}\nNach Behebung bitte erneut starten.".format(error), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
