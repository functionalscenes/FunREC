"""Progress bars while a scene loads: first its meshes are prepared, then every browser receives them."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager

import viser

PIECE = 2_000_000          # bytes sent between two steps of the bar
LARGE_CHANGE = 10_000_000  # once the scene is there, only changes above this size get a bar, not the color of a part
WAIT_FOR_BROWSER = 5.0     # seconds until a browser that stays silent gets the scene without a bar


class _Window:
    """A window over the page with a line of text and a bar. `gui` is that of one browser or of all."""

    def __init__(self, gui: viser.GuiApi, title: str, text: str):
        self._modal = gui.add_modal(title)
        with self._modal:
            self._text = gui.add_markdown(text)
            self._bar = gui.add_progress_bar(0.0, animated=True)
        self._percent = 0

    def update(self, share: float, text: str | None = None) -> None:
        percent = int(100 * min(max(share, 0.0), 1.0))
        if percent != self._percent:
            self._percent = self._bar.value = percent
            if text is not None:
                self._text.content = text

    def close(self) -> None:
        if not self._modal.closed:
            self._modal.close()


@contextmanager
def preparing(server: viser.ViserServer, name: str):
    """Show a bar in every browser meanwhile. Gives the function that takes the finished share, 0 to 1."""
    window = _Window(server.gui, f"Loading {name}", "Preparing the meshes. The next time this is faster.")
    try:
        yield window.update
    finally:
        window.close()


def _mesh_bytes(message) -> int:
    """The size of the mesh that a message to the browser carries, 0 for all other messages."""
    data = getattr(getattr(message, "props", None), "glb_data", None)
    if data is None:
        data = (getattr(message, "updates", None) or {}).get("glb_data")
    return len(data) if data is not None else 0


class Transfer:
    """Sends the meshes to each browser piece by piece, with a bar, and knows which browsers have them.

    The pieces go through viser's internal message buffer. Without that buffer, the scene is sent in one
    message, without a bar.
    """

    def __init__(self, server: viser.ViserServer, name: str, on_loaded):
        """on_loaded() is called, on another thread, each time a browser has received the scene."""
        self.server, self.name = server, name
        self.loaded: set[int] = set()   # client IDs
        self._on_loaded = on_loaded
        server.on_client_disconnect(lambda client: self.loaded.discard(client.client_id))
        self._buffer = getattr(getattr(server, "_websock_server", None), "_broadcast_buffer", None)
        if hasattr(self._buffer, "window_generator") and hasattr(self._buffer, "message_from_id"):
            windows = self._buffer.window_generator
            self._buffer.window_generator = lambda client_id: self._split(windows(client_id), client_id)
        else:
            server.on_client_connect(lambda client: self._finished(client.client_id))

    def anyone_ready(self) -> bool:
        """Whether a connected browser has the whole scene."""
        return any(client_id in self.loaded for client_id in self.server.get_clients())

    def _finished(self, client_id: int) -> None:
        if client_id not in self.loaded:
            self.loaded.add(client_id)
            self._on_loaded()

    async def _find_client(self, client_id: int):
        """viser lists a browser only after its first message."""
        for _ in range(int(WAIT_FOR_BROWSER / 0.02)):
            client = self.server.get_clients().get(client_id)
            if client is not None:
                return client
            await asyncio.sleep(0.02)
        return None

    async def _split(self, windows, client_id: int):
        """The same messages in the same order. The code after a `yield` runs when the piece has been sent."""
        bar, sent, total = None, 0, 0
        async for window in windows:
            size = sum(map(_mesh_bytes, window))
            if size == 0:
                if total:  # a mesh was replaced while it was sent, so the rest never came
                    sent = total
                yield window
            elif total == 0:
                # A new browser gets the whole scene, in one or more windows; later only what changes.
                size = size if client_id in self.loaded else max(
                    size, sum(map(_mesh_bytes, list(self._buffer.message_from_id.values()))))
                sent, total = 0, size
            piece, piece_size = [], 0
            for message in window if sent < total else ():
                mesh = _mesh_bytes(message)
                if mesh and bar is None and total > (LARGE_CHANGE if client_id in self.loaded else PIECE):
                    if piece:
                        yield piece
                        piece = []
                    client = await self._find_client(client_id)
                    if client is not None:
                        bar = _Window(client.gui, f"Loading {self.name}", self._text(0, total))
                        client.flush()
                        await asyncio.sleep(0.05)  # the bar has its own way to the browser; let it go first
                piece.append(message)
                piece_size += mesh
                if piece_size >= PIECE:
                    yield piece
                    sent += piece_size
                    piece, piece_size = [], 0
                    if bar is not None:
                        bar.update(sent / total, self._text(sent, total))
                        await asyncio.sleep(0)
            if piece:
                yield piece
                sent += piece_size
            if total and sent >= total:
                if bar is not None:
                    bar.close()
                bar, sent, total = None, 0, 0
                self._finished(client_id)

    @staticmethod
    def _text(sent: int, total: int) -> str:
        return f"Sending the scene to your browser, {sent / 1e6:.0f} of {total / 1e6:.0f} MB."
