"""Plugin class wiring PromptEnhancerNode into the Scope node registry."""

import logging

from scope.core.plugins import hookimpl

from .node import PromptEnhancerNode

logger = logging.getLogger(__name__)


class PromptEnhancerPlugin:
    """Registers the Prompt Enhancer node."""

    @hookimpl
    def register_nodes(self, register):
        register(PromptEnhancerNode)
        logger.info("Registered Prompt Enhancer node")
