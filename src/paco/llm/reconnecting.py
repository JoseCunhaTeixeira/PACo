"""A model server asked again while it refuses or drops the connection (a tunnel or a proxy in front
of it restarting): the waits doubling from 1 s, for a budget; a timeout not asked again, the server
was there. A function of the request to make, for both clients (paco.llm.model, paco.llm.claude)."""

import logging
from collections.abc import Awaitable, Callable

from openai import APIConnectionError, APITimeoutError

logger = logging.getLogger(__name__)


async def reconnecting[T](
    create: Callable[[], Awaitable[T]],
    server: object,
    reconnect_s: float,
    sleep: Callable[[float], Awaitable[None]],
) -> T:
    """`create`'s result, asked again while the model server at `server` refuses or drops the
    connection, the waits doubling from 1 s, for `reconnect_s` at most; then its error. A timeout
    is not asked again: the server was there."""
    waited_s, wait_s = 0.0, 1.0
    while True:
        try:
            return await create()
        except APITimeoutError:
            raise
        except APIConnectionError as error:
            left_s = reconnect_s - waited_s
            if left_s <= 0:
                raise
            pause_s = min(wait_s, left_s)
            logger.warning(
                "The model server at %s did not answer (%s): asked again in %g s",
                server,
                error,
                pause_s,
            )
            await sleep(pause_s)
            waited_s, wait_s = waited_s + pause_s, wait_s * 2
