"""`liveness-worker`: takes analysis jobs from Redis and runs the colour-challenge verification.

Run several for throughput; each handles one job at a time.
"""

import asyncio
import logging
import signal

from liveness_service.container import build_container
from liveness_service.core.redis import RedisManager
from liveness_service.core.settings import get_settings
from liveness_service.services.analysis import AnalysisService

logger = logging.getLogger(__name__)
# how often the loop wakes up while the queue is empty. Must stay below the Redis client's socket_timeout
# (redis-py default 5 s): BRPOP blocks on the socket, and a longer block is read as a timeout and kills the worker.
POLL_SECONDS = 2


async def run():
    container = build_container(get_settings())
    redis = container.resolve(RedisManager)
    await redis.connect()
    analysis = container.resolve(AnalysisService)
    repository, storage, tusd = analysis.repo, analysis.storage, analysis.tusd
    if storage:
        await storage.connect()
    else:
        logger.warning("S3_BUCKET unset: videos stay in tusd's directory after analysis")

    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):  # finish the current job, then exit
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    logger.info("liveness worker ready")
    try:
        while not stop.is_set():
            job = await repository.next_analysis(POLL_SECONDS)
            if job:
                await analysis.run(job)
    finally:
        await tusd.aclose()
        if storage:
            await storage.close()
        await redis.disconnect()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run())
