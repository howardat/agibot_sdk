import logging
from dotenv import load_dotenv
import os
import time
import sys

from linksoul_agentsdk import (
    AgentAuthCallback,
    AgentParam,
    AgentSdk,
    IdGenerator,
)
from linksoul_agentsdk.passive import Asr2LlmCallback, Asr2LlmResponse

load_dotenv()
api = os.getenv("AGIBOT_API")
app_id = os.getenv("AGIBOT_APPID")
app_key = os.getenv("AGIBOT_APPKEY")

# Set up clean logging to monitor your connection health
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("AgentApplication")


class MyAuth(AgentAuthCallback):
    def on_auth_state(self, app_id: str, code: int, msg: str) -> None:
        if code == 0:
            logger.info(f"Connection authenticated successfully for App ID: {app_id}")
        else:
            logger.error(f"Authentication failed! code={code}, msg={msg}")


class MyCallback(Asr2LlmCallback):
    def on_request(
        self,
        agent_id: str,
        event_id: str,
        text: str,
        param: AgentParam,
        response: Asr2LlmResponse,
    ) -> None:
        if not text:
            return

        logger.info(f"Received text from Agent [{agent_id}]: {text}")
        item_id = IdGenerator.generate_item_id()

        # Always barge in/interrupt to register responsiveness
        response.on_interrupt(event_id, "chat", None)

        if "forward" in text.lower() or "向前" in text:
            skill_param = (
                AgentParam.create()
                .set_string("movement", "move_forward")
                .set_integer("meter", 10)
            )
            response.on_skill(event_id, item_id, "movement", "move_forward", skill_param)

        # Streaming response back to the platform
        response.on_llm_item_delta(event_id, item_id, "Sure, on it.")
        response.on_llm_item_done(event_id, item_id)
        response.on_llm_done(event_id)


def main() -> None:
    # 1) Instantiate SDK (Singleton setup)
    sdk = AgentSdk.create(
        url="wss://open.agibot.com/api/V1/open-portal/app/wss/agent-sdk",
        app_id=app_id,
        app_key=app_key,
        app_secret=api
    )

    # 2) Register operational hooks
    sdk.register_auth(MyAuth())
    sdk.register_asr2_llm(MyCallback(sdk))

    # 3) Initialize WebSocket
    # Under the hood, this sets up the native heartbeat and reconnection threads.
    logger.info("Initializing Agent SDK connection...")
    sdk.initialize()

    # 4) Main thread process blocker
    logger.info("Connection loop active. Monitoring events. Press Ctrl+C to disconnect cleanly.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutdown signal received. Exiting application process.")
        sys.exit(0)


if __name__ == "__main__":
    main()