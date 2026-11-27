"""Route parameters resolved from the app's punq container (liveness_service.container), e.g. `sessions: Sessions`."""

from typing import Annotated

import httpx
from fastapi import Depends, Request

from liveness_service.services.sessions import SessionService
from liveness_service.services.uploads import UploadService


def inject(service):
    def resolve(request: Request):
        return request.app.state.container.resolve(service)

    return Depends(resolve)


Sessions = Annotated[SessionService, inject(SessionService)]
Uploads = Annotated[UploadService, inject(UploadService)]
Tusd = Annotated[httpx.AsyncClient, inject(httpx.AsyncClient)]  # the client on tusd
