"""Composition root: every service the API and the worker use, wired by punq from constructor type hints.

Objects are built lazily on first resolve, so the API never loads YuNet and the worker never builds the upload
service. Connecting (Redis, S3) and closing stay with the process that owns them: api/http/app.py and
workers/analysis_worker.py. Tests swap a dependency by registering it again: the last registration wins.
"""

import httpx
import punq

from liveness_service.core import tusd_client
from liveness_service.core.logger import LoggerProvider
from liveness_service.core.redis import RedisManager
from liveness_service.core.s3 import AsyncS3Client
from liveness_service.core.settings import Settings
from liveness_service.ml.colour_challenge.regions import FaceRegions
from liveness_service.repositories.audit_repository import AuditStore, SQLiteAuditStore
from liveness_service.repositories.session_repository import SessionRepository
from liveness_service.services.analysis import AnalysisService
from liveness_service.services.sessions import SessionService
from liveness_service.services.uploads import UploadService


def build_container(settings: Settings) -> punq.Container:
    container = punq.Container()
    singleton = punq.Scope.singleton
    container.register(Settings, instance=settings)
    container.register(LoggerProvider, scope=singleton)
    container.register(SessionRepository, scope=singleton)
    # punq calls factories without arguments, so these close over settings / the container
    container.register(
        RedisManager,
        factory=lambda: RedisManager(container.resolve(LoggerProvider), settings).add(
            container.resolve(SessionRepository)
        ),
        scope=singleton,
    )
    container.register(
        httpx.AsyncClient, factory=lambda: tusd_client.create_client(settings), scope=singleton
    )  # talks to tusd
    container.register(AuditStore, factory=lambda: SQLiteAuditStore(settings.audit_db_path), scope=singleton)
    container.register(
        FaceRegions,
        factory=lambda: FaceRegions(settings.yunet_model_path, settings.yunet_score_threshold),
        scope=singleton,
    )
    if settings.s3_bucket:  # unregistered: AnalysisService gets storage=None and videos stay with tusd
        container.register(AsyncS3Client, scope=singleton)
    container.register(SessionService, scope=singleton)
    container.register(UploadService, scope=singleton)
    container.register(AnalysisService, scope=singleton)
    return container
