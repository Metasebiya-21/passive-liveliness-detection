"""One analysis job: run the colour-challenge verifier on an uploaded capture, decide, audit, notify."""

import asyncio
import logging
import time

import httpx

from liveness_service.core.s3 import AsyncS3Client
from liveness_service.core.settings import Settings
from liveness_service.enums import Decision, SessionStatus
from liveness_service.exceptions import VideoUnreadableError
from liveness_service.ml.colour_challenge.regions import FaceRegions
from liveness_service.ml.colour_challenge.signals import ShownStep, VerifierConfig
from liveness_service.ml.colour_challenge.verifier import verify_video
from liveness_service.repositories.audit_repository import AuditRecord, AuditStore
from liveness_service.repositories.session_repository import SessionRepository
from liveness_service.schemas.outbound.liveness import Analysing
from liveness_service.services.sessions import SessionService

logger = logging.getLogger(__name__)


def verifier_config(settings):
    return VerifierConfig(
        resample_hz=settings.verifier_resample_hz,
        max_lag_ms=settings.verifier_max_lag_ms,
        step_window_ms=settings.verifier_step_window_ms,
        min_face_frame_ratio=settings.verifier_min_face_frame_ratio,
        min_response_amplitude=settings.verifier_min_response_amplitude,
        pass_min_correlation=settings.verifier_pass_min_correlation,
        pass_min_step_match=settings.verifier_pass_min_step_match,
        pass_min_face_bg_ratio=settings.verifier_pass_min_face_bg_ratio,
    )


def shown_steps(session):
    """The colours as actually displayed, from the display log, in recording time (ms since video t=0).
    Colours come from the server's sequence, never from the client."""
    log, sequence = session["display_log"], session["colour_sequence"]
    t0 = log["recording_started_at_ms"]
    steps = sorted(log["steps"], key=lambda s: s["shown_at_ms"])
    return [ShownStep(shown_at_ms=s["shown_at_ms"] - t0, rgb=tuple(sequence[s["index"]]["rgb"])) for s in steps]


class AnalysisService:
    def __init__(
        self,
        repository: SessionRepository,
        sessions: SessionService,
        audit_store: AuditStore,
        settings: Settings,
        regions: FaceRegions,
        # plain (not `X | None`) hints so punq injects them when registered, and passes None when not
        storage: AsyncS3Client = None,
        tusd: httpx.AsyncClient = None,
    ):
        self.repo = repository
        self.sessions = sessions
        self.audit = audit_store
        self.settings = settings
        self.regions = regions  # FaceRegions (YuNet), loaded once per worker
        self.storage = storage  # AsyncS3Client, or None to leave videos with tusd
        self.tusd = tusd  # httpx client on tusd (tusd_client.create_client), deletes archived uploads

    async def run(self, job):
        session_id, upload_id = job["session_id"], job["upload_id"]
        session = await self.repo.get(session_id)
        if session is None:
            logger.warning("analysis skipped: session %s expired before it ran", session_id)
            return
        started_at = int(time.time())
        if not await self.repo.advance_status(session_id, SessionStatus.ANALYSING, analysis_started_at=started_at):
            return  # already analysed (duplicate job)
        await self.repo.publish(session_id, "analysing", Analysing())

        outcome, scores, error, status = None, {}, None, SessionStatus.DONE
        try:
            if not session.get("display_log"):
                error = "missing display log"
            else:
                path = self.settings.tusd_data_dir / upload_id
                outcome, scores = await asyncio.to_thread(
                    verify_video, path, shown_steps(session), verifier_config(self.settings), self.regions
                )
        except VideoUnreadableError as err:
            error = str(err)
        except Exception:
            logger.exception("colour-challenge analysis failed for session %s", session_id)
            error, status = "analysis failed", SessionStatus.FAILED

        decision = outcome.to_decision() if outcome else Decision.RETRY
        result = {"outcome": outcome and str(outcome), "scores": scores, "error": error}
        await asyncio.to_thread(
            self.audit.record,
            AuditRecord(
                session_id=session_id,
                decision=decision,
                outcome=result["outcome"],
                scores=scores,
                error=error,
                timings={
                    **{k: session.get(k) for k in ("created_at", "capture_started_at_ms", "uploaded_at")},
                    "analysis_started_at": started_at,
                    "analysed_at": int(time.time()),
                },
            ),
        )
        await self.sessions.finish(session_id, decision, result, status=status)
        logger.info("liveness session %s: %s", session_id, decision)  # decision only; scores are in the audit
        await self._archive(session_id, upload_id, decision, result["outcome"])  # after the client has its answer

    async def _archive(self, session_id, upload_id, decision, outcome):
        """Move the video to S3 for later use, then have tusd delete its copy. Failures never touch the decision:
        the video then stays with tusd."""
        path = self.settings.tusd_data_dir / upload_id
        if self.storage is None or not path.exists():
            return
        key = f"{self.settings.s3_prefix}{session_id}"
        try:
            await self.storage.upload_file(
                path, key, {"decision": str(decision), "outcome": outcome or "", "upload_id": upload_id}
            )
        except Exception:
            logger.exception("archiving the video of session %s failed; tusd keeps it", session_id)
            return
        try:  # tus termination: tusd removes the file and its .info (post-terminate is a no-op on a finished session)
            response = await self.tusd.delete(upload_id, headers={"Tus-Resumable": "1.0.0"})
            if response.status_code != 204:
                logger.warning("tusd kept upload %s after archiving: HTTP %s", upload_id, response.status_code)
        except httpx.HTTPError:
            logger.exception("tusd kept upload %s after archiving", upload_id)
