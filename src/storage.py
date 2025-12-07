"""Supabase storage integration for document management."""
import io
from typing import List, Optional
from pathlib import Path
from supabase import create_client, Client
from config import settings
import logging

logger = logging.getLogger(__name__)


class SupabaseStorage:
    """Manage document storage in Supabase."""

    def __init__(self):
        """Initialize Supabase client."""
        if not settings.supabase_url or not settings.supabase_key:
            raise ValueError("Supabase credentials not configured")

        self.client: Client = create_client(settings.supabase_url, settings.supabase_key)
        self.bucket_name = "documents"

    def upload_file(self, file_bytes: bytes, filename: str) -> str:
        """
        Upload a file to Supabase storage.

        Args:
            file_bytes: File content as bytes
            filename: Name of the file

        Returns:
            Public URL of the uploaded file
        """
        try:
            # Upload file to Supabase storage
            response = self.client.storage.from_(self.bucket_name).upload(
                path=filename,
                file=file_bytes,
                file_options={"content-type": self._get_content_type(filename)}
            )

            logger.info(f"Uploaded {filename} to Supabase storage")

            # Get public URL
            public_url = self.client.storage.from_(self.bucket_name).get_public_url(filename)
            return public_url

        except Exception as e:
            logger.error(f"Failed to upload {filename}: {e}")
            raise

    def download_file(self, filename: str) -> bytes:
        """
        Download a file from Supabase storage.

        Args:
            filename: Name of the file

        Returns:
            File content as bytes
        """
        try:
            response = self.client.storage.from_(self.bucket_name).download(filename)
            logger.info(f"Downloaded {filename} from Supabase storage")
            return response

        except Exception as e:
            logger.error(f"Failed to download {filename}: {e}")
            raise

    def list_files(self) -> List[dict]:
        """
        List all files in the storage bucket.

        Returns:
            List of file metadata
        """
        try:
            files = self.client.storage.from_(self.bucket_name).list()
            return files

        except Exception as e:
            logger.error(f"Failed to list files: {e}")
            raise

    def delete_file(self, filename: str) -> bool:
        """
        Delete a file from Supabase storage.

        Args:
            filename: Name of the file

        Returns:
            True if successful
        """
        try:
            self.client.storage.from_(self.bucket_name).remove([filename])
            logger.info(f"Deleted {filename} from Supabase storage")
            return True

        except Exception as e:
            logger.error(f"Failed to delete {filename}: {e}")
            raise

    def _get_content_type(self, filename: str) -> str:
        """Get content type based on file extension."""
        ext = Path(filename).suffix.lower()
        content_types = {
            '.pdf': 'application/pdf',
            '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            '.txt': 'text/plain',
            '.md': 'text/markdown',
        }
        return content_types.get(ext, 'application/octet-stream')


# Singleton instance
_storage_instance: Optional[SupabaseStorage] = None


def get_storage() -> SupabaseStorage:
    """Get or create Supabase storage instance."""
    global _storage_instance
    if _storage_instance is None:
        _storage_instance = SupabaseStorage()
    return _storage_instance
