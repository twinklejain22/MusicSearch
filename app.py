import logging
import sys

from src.config import config
from src.database.db import verify_database
from src.graph.workflow import build_graph
from src.ui.chat_ui import build_app

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


def main() -> None:
    if not config.api_key:
        log.error("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        sys.exit(1)
    log.info("Database ready: %s", verify_database())
    graph = build_graph()  # compiled once, shared by all sessions
    build_app(graph).launch(server_name=config.host, server_port=config.port)


if __name__ == "__main__":
    main()