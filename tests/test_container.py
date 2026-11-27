"""The punq wiring the worker and the API start from."""

import httpx

from liveness_service.container import build_container
from liveness_service.core.redis import RedisManager
from liveness_service.core.s3 import AsyncS3Client
from liveness_service.core.settings import Settings
from liveness_service.ml.colour_challenge.regions import FaceRegions
from liveness_service.repositories.audit_repository import SQLiteAuditStore
from liveness_service.repositories.session_repository import SessionRepository
from liveness_service.services.analysis import AnalysisService
from liveness_service.services.sessions import SessionService
from liveness_service.services.uploads import UploadService


def test_worker_wiring_shares_one_repository(tmp_path):
    container = build_container(Settings(audit_db_path=tmp_path / "audit.sqlite3"))
    analysis = container.resolve(AnalysisService)
    repository = container.resolve(SessionRepository)
    assert analysis.repo is repository and analysis.sessions is container.resolve(SessionService)
    assert analysis.sessions.repo is repository and container.resolve(UploadService).repo is repository
    assert repository in container.resolve(RedisManager)._redis_dependents  # gets the client on connect()
    assert isinstance(analysis.regions, FaceRegions) and isinstance(analysis.audit, SQLiteAuditStore)
    assert isinstance(analysis.tusd, httpx.AsyncClient) and analysis.tusd is container.resolve(httpx.AsyncClient)
    assert analysis.storage is None  # no S3_BUCKET: videos stay with tusd


def test_s3_is_injected_when_a_bucket_is_set(tmp_path):
    container = build_container(Settings(audit_db_path=tmp_path / "audit.sqlite3", s3_bucket="captures"))
    assert isinstance(container.resolve(AnalysisService).storage, AsyncS3Client)
