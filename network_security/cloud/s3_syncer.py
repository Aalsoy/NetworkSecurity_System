import os
import subprocess

from network_security.logging.logger import logging


class S3Sync:
    """Optional AWS CLI wrapper for syncing artifacts to/from S3."""

    def sync_folder_to_s3(self, folder: str, aws_bucket_url: str) -> bool:
        if not os.path.exists(folder):
            raise ValueError(f"Folder does not exist: {folder}")

        try:
            result = subprocess.run(
                ["aws", "s3", "sync", folder, aws_bucket_url],
                check=True,
                capture_output=True,
                text=True,
            )
            logging.info("Synced %s to %s", folder, aws_bucket_url)
            return result.returncode == 0
        except FileNotFoundError as exc:
            raise RuntimeError("AWS CLI is not installed or not in PATH.") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"S3 sync failed: {exc.stderr.strip()}") from exc

    def sync_folder_from_s3(self, folder: str, aws_bucket_url: str) -> bool:
        os.makedirs(folder, exist_ok=True)
        try:
            result = subprocess.run(
                ["aws", "s3", "sync", aws_bucket_url, folder],
                check=True,
                capture_output=True,
                text=True,
            )
            logging.info("Synced %s to %s", aws_bucket_url, folder)
            return result.returncode == 0
        except FileNotFoundError as exc:
            raise RuntimeError("AWS CLI is not installed or not in PATH.") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"S3 sync failed: {exc.stderr.strip()}") from exc
