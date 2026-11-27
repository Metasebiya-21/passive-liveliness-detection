"""Long-term storage of capture videos in S3 (or S3-compatible, e.g. MinIO), for later evaluation and training."""

from contextlib import AsyncExitStack

from aiobotocore.session import get_session

from liveness_service.core.settings import Settings


def _secret(value):
    return value.get_secret_value() if value else None


class AsyncS3Client:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._stack = AsyncExitStack()
        self._client = None

    async def connect(self):
        s = self._settings
        # credentials left unset fall back to the default AWS chain (env, IAM role, ...)
        self._client = await self._stack.enter_async_context(
            get_session().create_client(
                "s3",
                endpoint_url=str(s.s3_endpoint_url) if s.s3_endpoint_url else None,
                region_name=s.s3_region,
                aws_access_key_id=_secret(s.s3_access_key_id),
                aws_secret_access_key=_secret(s.s3_secret_access_key),
            )
        )
        await self._client.head_bucket(Bucket=s.s3_bucket)  # fail at startup, not after the first analysis

    async def close(self):
        await self._stack.aclose()

    async def upload_file(self, path, key, metadata):
        """metadata: {str: str}, stored as the object's x-amz-meta-* headers."""
        with open(path, "rb") as body:
            await self._client.put_object(Bucket=self._settings.s3_bucket, Key=key, Body=body, Metadata=metadata)
