"""
Shared helpers for information silos.

A silo is a named, self-contained set of source pages plus its own Chroma
vector database, so you can keep (say) the dxw Playbook, a client's docs and
a pile of PDFs apart and ask questions against just one of them.

Each silo lives in its own folder:

    data/<silo>/raw/     - pages saved by crawler.py / pdf_crawler.py
    data/<silo>/index/   - the Chroma database built by build_index.py

If no silo is named, everything goes into the "_default" silo.
"""
import argparse
import os
import re

# PLAYBOOK_DATA_DIR moves the data folder; the Lambda functions use it to put
# the index somewhere writable (/tmp). Normally it's ./data next to this file.
DATA_DIR = os.environ.get("PLAYBOOK_DATA_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEFAULT_SILO = "_default"

# Letters, digits, "-" and "_"; must start with a letter, digit or "_" so a
# name can never be "." / ".." or look like a command-line flag.
_SILO_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")


def validate_silo_name(name: str) -> str:
    """Return `name` if it's a valid silo name, otherwise raise ValueError."""
    if not _SILO_NAME_RE.match(name or ""):
        raise ValueError(
            f"invalid silo name {name!r}: use 1-64 letters, digits, '-' or '_' "
            "(and don't start with '-')"
        )
    return name


def _silo_arg_type(value: str) -> str:
    try:
        return validate_silo_name(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def add_silo_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared --silo option to a script's argument parser."""
    parser.add_argument(
        "--silo",
        "-s",
        type=_silo_arg_type,
        default=DEFAULT_SILO,
        metavar="NAME",
        help=f"Information silo to use, e.g. dxw-playbook (default: {DEFAULT_SILO})",
    )


def silo_dir(silo: str) -> str:
    return os.path.join(DATA_DIR, validate_silo_name(silo))


def raw_dir(silo: str) -> str:
    return os.path.join(silo_dir(silo), "raw")


def index_dir(silo: str) -> str:
    return os.path.join(silo_dir(silo), "index")


def build_marker(silo: str) -> str:
    """File build_index.py removes when it starts rebuilding a silo and writes
    when it finishes, so a running web.py knows when to reopen that index."""
    return os.path.join(index_dir(silo), ".built")


def list_silos() -> list[str]:
    """Names of silos that have any crawled pages or a built index."""
    if not os.path.isdir(DATA_DIR):
        return []
    names = []
    for name in sorted(os.listdir(DATA_DIR)):
        if not _SILO_NAME_RE.match(name):
            continue
        if os.path.isdir(raw_dir(name)) or os.path.isdir(index_dir(name)):
            names.append(name)
    return names


def describe_available_silos() -> str:
    names = list_silos()
    if not names:
        return "No silos exist yet."
    return "Available silos: " + ", ".join(names)
