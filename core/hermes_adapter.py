import logging
from typing import Dict, Any, Optional, List
from .rotator import MultiKeyRotator
from .session import SessionManager

logger = logging.getLogger("HermesAdapter")

HERMES_SYSTEM_PROMPT = """
You are Hermes, a state-of-the-art AI assistant and autonomous agent created by Nous Research.
You possess advanced reasoning, coding, analytical, and structured synthesis skills.
You retain full conversational context across multi-turn interactions.
When providing information, be concise, precise, and highly analytical.
"""

class HermesAgentAdapter:
    """
    Adapter interfacing Hermes Agent conversational routines with the MultiKeyRotator.
    Guarantees state retention across turns and multi-key failovers.
    """
    def __init__(self, rotator: MultiKeyRotator, session_manager: Optional[SessionManager] = None):
        self.rotator = rotator
        self.session_manager = session_manager or SessionManager()

    def chat(
        self,
        user_message: str,
        session_id: Optional[str] = None,
        image_base64: Optional[str] = None,
        preferred_provider: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes an agent turn while preserving session context and rotating through keys.
        """
        if not session_id:
            session_id = self.session_manager.create_session(
                title="Hermes Agent Chat",
                system_prompt=HERMES_SYSTEM_PROMPT
            )

        images = [image_base64] if image_base64 else None
        self.session_manager.add_message(
            session_id=session_id,
            role="user",
            content=user_message,
            images=images
        )

        messages = self.session_manager.get_messages_for_llm(session_id)
        require_vision = bool(image_base64)

        result = self.rotator.execute_chat_completion(
            messages=messages,
            require_vision=require_vision,
            preferred_provider=preferred_provider,
            temperature=0.3
        )

        assistant_reply = result["content"]

        self.session_manager.add_message(
            session_id=session_id,
            role="assistant",
            content=assistant_reply
        )

        return {
            "session_id": session_id,
            "response": assistant_reply,
            "key_used": result["key_record"],
            "model_used": result["model"],
            "attempts_used": result["attempts_used"]
        }
