"""Image/artifact storage: local disk (default) or S3-compatible (AWS S3 / MinIO). The S3 path is written to
the boto3 API but has NOT been exercised against a real bucket in this repo's tests."""
from pathlib import Path
from typing import Protocol

from ..config import get_settings


class Storage(Protocol):
    def save(self, key: str, data: bytes) -> None: ...
    def read(self, key: str) -> bytes: ...
    def delete_prefix(self, prefix: str) -> None: ...


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root not in p.parents:  # path traversal guard
            raise ValueError("invalid storage key")
        return p

    def save(self, key, data):
        p = self._p(key); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)

    def read(self, key):
        return self._p(key).read_bytes()

    def delete_prefix(self, prefix):
        import shutil
        shutil.rmtree(self._p(prefix), ignore_errors=True)


class S3Storage:
    def __init__(self):
        import boto3
        s = get_settings()
        self.bucket = s.s3_bucket
        self.c = boto3.client("s3", endpoint_url=s.s3_endpoint_url, region_name=s.s3_region,
                              aws_access_key_id=s.aws_access_key_id, aws_secret_access_key=s.aws_secret_access_key)

    def save(self, key, data):
        self.c.put_object(Bucket=self.bucket, Key=key, Body=data, ServerSideEncryption="AES256") if not get_settings().s3_endpoint_url \
            else self.c.put_object(Bucket=self.bucket, Key=key, Body=data)

    def read(self, key):
        return self.c.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def delete_prefix(self, prefix):
        for o in self.c.list_objects_v2(Bucket=self.bucket, Prefix=prefix).get("Contents", []):
            self.c.delete_object(Bucket=self.bucket, Key=o["Key"])


_storage = None


def get_storage() -> Storage:
    global _storage
    if _storage is None:
        s = get_settings()
        _storage = S3Storage() if s.storage_backend == "s3" else LocalStorage(s.data_dir / "storage")
    return _storage


def reset_storage():
    global _storage
    _storage = None
