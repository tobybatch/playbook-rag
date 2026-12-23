"""
Copy a silo's Chroma index from S3 to the function's local disk.

Terraform uploads data/<silo>/index/ to s3://<bucket>/indexes/<silo>/ and
passes a hash of those files to the function, so a rebuilt index gives the
function a new configuration and therefore fresh instances, each of which
copies the index once when it starts.
"""
import logging
import os
import shutil

import boto3

log = logging.getLogger(__name__)


def sync_index(bucket: str, prefix: str, dest: str) -> int:
    """Download every object under `prefix` into `dest` (replacing it). Returns the file count."""
    prefix = prefix.rstrip("/") + "/"
    dest = os.path.abspath(dest)
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)

    s3 = boto3.client("s3")
    count = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            relative = obj["Key"][len(prefix):]
            if not relative or relative.endswith("/"):
                continue
            target = os.path.abspath(os.path.join(dest, relative))
            if not target.startswith(dest + os.sep):
                log.warning("skipping %s: outside the index folder", obj["Key"])
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            s3.download_file(bucket, obj["Key"], target)
            count += 1
    log.info("copied %d index files from s3://%s/%s to %s", count, bucket, prefix, dest)
    return count
