#!/usr/bin/env python3
"""
Graphiti MCP Server - Exposes Graphiti functionality through the Model Context Protocol (MCP)
"""

import argparse
import asyncio
import importlib
import importlib.util
import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, Union, cast

import traceback  # Added for detailed error logging
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError  # Added for specific error handling
from pydantic import BaseModel, Field

from graphiti_core import Graphiti
from graphiti_core.edges import EntityEdge
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.search.search_config_recipes import (
    COMBINED_HYBRID_SEARCH_RRF,
    NODE_HYBRID_SEARCH_NODE_DISTANCE,
    NODE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from entities import get_entities, get_entity_subset, register_entity
from constants import DEFAULT_LOG_LEVEL, DEFAULT_LLM_MODEL, ENV_GRAPHITI_LOG_LEVEL

load_dotenv()

# The ENTITIES dictionary is managed by the registry in mcp_server.entities
# NOTE: This global reference is only used for predefined entity subsets below.
# For the latest entities, always use get_entities() directly.
ENTITIES = get_entities()

# Predefined entity sets for different use cases
REQUIREMENT_ONLY_ENTITIES = get_entity_subset(['Requirement'])
PREFERENCE_ONLY_ENTITIES = get_entity_subset(['Preference'])
PROCEDURE_ONLY_ENTITIES = get_entity_subset(['Procedure'])


# Type definitions for API responses
class ErrorResponse(TypedDict):
    error: str


class SuccessResponse(TypedDict):
    message: str


class NodeResult(TypedDict):
    uuid: str
    name: str
    summary: str
    labels: list[str]
    group_id: str
    created_at: str
    attributes: dict[str, Any]


class NodeSearchResponse(TypedDict):
    message: str
    nodes: list[NodeResult]


class FactSearchResponse(TypedDict):
    message: str
    facts: list[dict[str, Any]]


class EpisodeSearchResponse(TypedDict):
    message: str
    episodes: list[dict[str, Any]]


class StatusResponse(TypedDict):
    status: str
    message: str


# Server configuration classes
class GraphitiConfig(BaseModel):
    """Configuration for Graphiti client.

    Centralizes all configuration parameters for the Graphiti client,
    including database connection details and LLM settings.
    """

    neo4j_uri: str = 'bolt://localhost:7687'
    neo4j_user: str = 'neo4j'
    neo4j_password: str = 'password'
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    model_name: Optional[str] = None
    embedding_model: str = 'text-embedding-3-large'
    embedding_provider: str = 'cloud'   # 'cloud' (LogiQ/OpenAI) or 'local' (Ollama)
    embedding_base_url: Optional[str] = None  # override for local: http://localhost:11434/v1
    embedding_dim: int = 1024           # 3072 for text-embedding-3-large, 768 for nomic-embed-text
    llm_provider: str = 'openai'        # 'openai' (LogiQ /openai/v1) or 'anthropic' (LogiQ /anthropic/v1)
    anthropic_base_url: Optional[str] = None  # override Anthropic endpoint
    small_model_name: Optional[str] = None  # override for ModelSize.small calls (defaults to model_name on LogiQ)
    group_id: Optional[str] = None
    use_custom_entities: bool = False
    # entity_subset: Optional[list[str]] = None # REMOVED: This is now controlled by loading mechanism via --entities arg

    @classmethod
    def from_env(cls) -> 'GraphitiConfig':
        """Create a configuration instance from environment variables."""
        neo4j_uri = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
        neo4j_user = os.environ.get('NEO4J_USER', 'neo4j')
        neo4j_password = os.environ.get('NEO4J_PASSWORD', 'password')
        openai_api_key = os.environ.get('OPENAI_API_KEY')
        openai_base_url = os.environ.get('OPENAI_BASE_URL')
        model_name = os.environ.get('MODEL_NAME')
        embedding_model = os.environ.get('EMBEDDING_MODEL', 'text-embedding-3-large')
        embedding_provider = os.environ.get('EMBEDDING_PROVIDER', 'cloud').lower()
        embedding_base_url = os.environ.get('EMBEDDING_BASE_URL')  # local override
        embedding_dim = int(os.environ.get('EMBEDDING_DIM', '1024'))
        llm_provider = os.environ.get('LLM_PROVIDER', 'openai').lower()
        anthropic_base_url = os.environ.get('ANTHROPIC_BASE_URL')  # LogiQ default below
        small_model_name = os.environ.get('SMALL_MODEL_NAME') or model_name  # LogiQ has no nano variant; reuse main model

        # Environment context check for password hardening
        # Use GRAPHITI_ENV if set, else treat as non-dev
        env_context = os.environ.get('GRAPHITI_ENV', '').lower()
        if (
            neo4j_password == 'password'
            and env_context not in ('dev', 'development')
        ):
            raise ValueError(
                "Default Neo4j password 'password' is insecure and not allowed in non-development environments. "
                "Set a strong NEO4J_PASSWORD."
            )

        return cls(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
            model_name=model_name,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
            embedding_base_url=embedding_base_url,
            embedding_dim=embedding_dim,
            llm_provider=llm_provider,
            anthropic_base_url=anthropic_base_url,
            small_model_name=small_model_name,
        )


class MCPConfig(BaseModel):
    """Configuration for MCP server."""

    transport: str


# Configure logging
log_level_str = os.environ.get(ENV_GRAPHITI_LOG_LEVEL, 'info').upper()
log_level = getattr(logging, log_level_str, DEFAULT_LOG_LEVEL)

logging.basicConfig(
    level=log_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)
logger.info(f'Initial logging configured with level: {logging.getLevelName(log_level)}')

# Function to reconfigure logging level based on final decision
def configure_logging(level_name: str):
    """
    Configure or reconfigure the logging level based on a string level name.
    
    Args:
        level_name: A string representation of the logging level ('debug', 'info', etc.)
    """
    global logger, log_level
    level_name_upper = level_name.upper()
    new_level = getattr(logging, level_name_upper, DEFAULT_LOG_LEVEL)
    if new_level != log_level:  # Only reconfigure if level changes
        log_level = new_level
        logging.getLogger().setLevel(log_level)  # Set level on root logger
        # Re-get logger instance for safety
        logger = logging.getLogger(__name__)
        logger.info(f"Logging level reconfigured to: {logging.getLevelName(log_level)}")
    else:
        logger.info(f"Logging level remains at: {logging.getLevelName(log_level)}")

# Create global config instance
config = GraphitiConfig.from_env()

# MCP server instructions
GRAPHITI_MCP_INSTRUCTIONS = """
Welcome to Graphiti MCP - a memory service for AI agents built on a knowledge graph. Graphiti performs well
with dynamic data such as user interactions, changing enterprise data, and external information.

Graphiti transforms information into a richly connected knowledge network, allowing you to 
capture relationships between concepts, entities, and information. The system organizes data as episodes 
(content snippets), nodes (entities), and facts (relationships between entities), creating a dynamic, 
queryable memory store that evolves with new information. Graphiti supports multiple data formats, including 
structured JSON data, enabling seamless integration with existing data pipelines and systems.

Facts contain temporal metadata, allowing you to track the time of creation and whether a fact is invalid 
(superseded by new information).

Key capabilities:
1. Add episodes (text, messages, or JSON) to the knowledge graph with the add_episode tool
2. Search for nodes (entities) in the graph using natural language queries with search_nodes
3. Find relevant facts (relationships between entities) with search_facts
4. Retrieve specific entity edges or episodes by UUID
5. Manage the knowledge graph with tools like delete_episode, delete_entity_edge, and clear_graph

The server connects to a database for persistent storage and uses language models for certain operations. 
Each piece of information is organized by group_id, allowing you to maintain separate knowledge domains.

When adding information, provide descriptive names and detailed content to improve search quality. 
When searching, use specific queries and consider filtering by group_id for more relevant results.

For optimal performance, ensure the database is properly configured and accessible, and valid 
API keys are provided for any language model operations.
"""


# MCP server instance
mcp = FastMCP(
    'graphiti',
    instructions=GRAPHITI_MCP_INSTRUCTIONS,
)


# Initialize Graphiti client
graphiti_client: Optional[Graphiti] = None


async def initialize_graphiti(llm_client: Optional[LLMClient] = None, destroy_graph: bool = False):
    """Initialize the Graphiti client with the provided settings.

    Args:
        llm_client: Optional LLMClient instance to use for LLM operations
        destroy_graph: Optional boolean to destroy all Graphiti graphs
    """
    global graphiti_client

    # If no client is provided, create one based on LLM_PROVIDER (openai or anthropic)
    if not llm_client:
        if not config.openai_api_key:
            raise ValueError('OPENAI_API_KEY must be set when not using a custom LLM client')
        llm_config = LLMConfig(api_key=config.openai_api_key)
        if config.model_name:
            llm_config.model = config.model_name
        # Set small_model — graphiti's default is gpt-4.1-nano which LogiQ rejects.
        # Reuse the main model name unless explicitly overridden via env.
        if config.small_model_name:
            llm_config.small_model = config.small_model_name
        if config.llm_provider == 'anthropic':
            from graphiti_core.llm_client.anthropic_client import AnthropicClient
            from anthropic import AsyncAnthropic
            base_url = config.anthropic_base_url or 'https://logiq-llm-gw.logitech.io/anthropic'
            anth = AsyncAnthropic(api_key=config.openai_api_key, base_url=base_url, max_retries=1)
            llm_client = AnthropicClient(config=llm_config, client=anth)
            logger.info(f'LLM provider: anthropic model={config.model_name} url={base_url}')
        else:
            if config.openai_base_url:
                llm_config.base_url = config.openai_base_url
            llm_client = OpenAIClient(config=llm_config)
            logger.info(f'LLM provider: openai model={config.model_name} url={config.openai_base_url}')

    if not config.neo4j_uri or not config.neo4j_user or not config.neo4j_password:
        raise ValueError('NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD must be set')

    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    if config.embedding_provider == 'local':
        # Local Ollama — OpenAI-compatible endpoint, no auth required
        embedder = OpenAIEmbedder(config=OpenAIEmbedderConfig(
            api_key='ollama',
            base_url=config.embedding_base_url or 'http://localhost:11434/v1',
            embedding_model=config.embedding_model,
            embedding_dim=config.embedding_dim,
        ))
        logger.info(
            f'Embedding provider: local (Ollama) '
            f'model={config.embedding_model} dim={config.embedding_dim} '
            f'url={config.embedding_base_url or "http://localhost:11434/v1"}'
        )
    else:
        # Cloud — LogiQ gateway or OpenAI
        embedder = OpenAIEmbedder(config=OpenAIEmbedderConfig(
            api_key=config.openai_api_key or os.environ.get('OPENAI_API_KEY', ''),
            base_url=config.openai_base_url or os.environ.get('OPENAI_BASE_URL'),
            embedding_model=config.embedding_model,
            embedding_dim=config.embedding_dim,
        ))
        logger.info(
            f'Embedding provider: cloud '
            f'model={config.embedding_model} dim={config.embedding_dim}'
        )

    graphiti_client = Graphiti(
        uri=config.neo4j_uri,
        user=config.neo4j_user,
        password=config.neo4j_password,
        llm_client=llm_client,
        embedder=embedder,
    )

    if destroy_graph:
        logger.info('Destroying graph...')
        await clear_data(graphiti_client.driver)

    # Initialize the graph database with Graphiti's indices
    await graphiti_client.build_indices_and_constraints()
    logger.info('Graphiti client initialized successfully')


def format_fact_result(edge: EntityEdge) -> dict[str, Any]:
    """Format an entity edge into a readable result.

    Since EntityEdge is a Pydantic BaseModel, we can use its built-in serialization capabilities.

    Args:
        edge: The EntityEdge to format

    Returns:
        A dictionary representation of the edge with serialized dates and excluded embeddings
    """
    return edge.model_dump(
        mode='json',
        exclude={
            'fact_embedding',
        },
    )


# Dictionary to store queues for each group_id
# Each queue is a list of tasks to be processed sequentially
episode_queues: dict[str, asyncio.Queue] = {}
# Dictionary to track if a worker is running for each group_id
queue_workers: dict[str, bool] = {}

# Coarse in-flight tracker for memory_health visibility.
# Each in-flight add_episode registers an entry on start, removes on exit.
# Surfaced via memory_health so callers can tell "still working" from "stuck".
# op_id -> {episode_name, group_id, stage, started_at_iso, started_monotonic}
IN_FLIGHT_OPERATIONS: dict[str, dict] = {}


def _register_in_flight(op_id: str, episode_name: str, group_id: str, stage: str = 'processing') -> None:
    import time as _t
    IN_FLIGHT_OPERATIONS[op_id] = {
        'episode_name': episode_name,
        'group_id': group_id,
        'stage': stage,
        'started_at': datetime.now(timezone.utc).isoformat(),
        'started_monotonic': _t.monotonic(),
    }


def _update_in_flight_stage(op_id: str, stage: str) -> None:
    if op_id in IN_FLIGHT_OPERATIONS:
        IN_FLIGHT_OPERATIONS[op_id]['stage'] = stage


def _clear_in_flight(op_id: str) -> None:
    IN_FLIGHT_OPERATIONS.pop(op_id, None)


async def process_episode_queue(group_id: str):
    """Process episodes for a specific group_id sequentially.

    This function runs as a long-lived task that processes episodes
    from the queue one at a time.
    """
    global queue_workers

    logger.info(f'Starting episode queue worker for group_id: {group_id}')
    queue_workers[group_id] = True

    try:
        while True:
            # Get the next episode processing function from the queue
            # This will wait if the queue is empty
            process_func = await episode_queues[group_id].get()

            try:
                # Process the episode
                await process_func()
            except Exception as e:
                logger.error(f'Error processing queued episode for group_id {group_id}: {str(e)}')
            finally:
                # Mark the task as done regardless of success/failure
                episode_queues[group_id].task_done()
    except asyncio.CancelledError:
        logger.info(f'Episode queue worker for group_id {group_id} was cancelled')
    except Exception as e:
        logger.error(f'Unexpected error in queue worker for group_id {group_id}: {str(e)}')
    finally:
        queue_workers[group_id] = False
        logger.info(f'Stopped episode queue worker for group_id: {group_id}')


@mcp.tool()
async def add_episode(
    name: str,
    # MODIFIED: Always expect a string now
    episode_body: str,
    group_id: Optional[str] = None,
    # MODIFIED: Replaced 'source' with 'format'
    format: str = 'text', # 'text', 'json', or 'message'
    source_description: str = '',
    uuid: Optional[str] = None,
    entity_subset: Optional[list[str]] = None,
    wait_for_completion: bool = True,
    source_ref: Optional[str] = None,
) -> Union[SuccessResponse, ErrorResponse]:
    """Add an episode to the Graphiti knowledge graph.

    By default this is **synchronous and durable**: the call only returns once
    the episode has been written to Neo4j (or fails with a real error). Each call
    takes ~25-45s due to LLM extraction. Pass `wait_for_completion=False` for
    legacy fire-and-forget queueing — note that queued episodes are RAM-only and
    will be lost if the MCP server restarts.

    Args:
        name (str): Name of the episode
        episode_body (str): Supply the episode as **one stringified JSON blob**.
                           • Triple‑escape all quotes so the inner JSON is valid inside the outer JSON args.
                           • If format='json' → string must contain valid JSON.
                           • If format='text' | 'message' → string is treated as raw text.
        group_id (str, optional): A unique ID for this graph. Defaults to config.
        format (str, optional): How to interpret the `episode_body` string ('text', 'json', 'message'). Defaults to 'text'.
        source_description (str, optional): Description of the source.
        uuid (str, optional): Optional UUID for the episode.
        entity_subset (list[str], optional): Optional list of entity names to use.
        wait_for_completion (bool, optional): If True (default), block until the
            episode is durably written and return real success/failure. If False,
            queue in-memory and return immediately — fast but lossy on restart.
        source_ref (str, optional): Dereferenceable pointer to the origin of this
            information. Stored on the episode node and surfaced in all search results.
            Supported schemes: file:///path/to/file.md#L42, gdoc:DOC_ID, gsheet:SHEET_ID,
            gmail:msg:MESSAGE_ID, gcal:event:EVENT_ID, url:https://example.com/page.
            Use this so recalled facts can always be traced back to their source of truth.
    """
    # ---> Logging <---
    logger.debug(f"Entered add_episode for '{name}' with format '{format}'")
    global graphiti_client, episode_queues, queue_workers

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        # Map string format to EpisodeType enum - Default to text
        source_type = EpisodeType.text
        if format.lower() == 'message':
            source_type = EpisodeType.message
        elif format.lower() == 'json':
            source_type = EpisodeType.json
        # ---> Logging <---
        logger.debug(f"Determined source_type: {source_type} based on format: {format}")

        # Use the provided group_id or fall back to the default from config
        effective_group_id = group_id if group_id is not None else config.group_id
        group_id_str = str(effective_group_id) if effective_group_id is not None else ''
        logger.debug(f"Effective group_id: {group_id_str}")

        assert graphiti_client is not None, 'graphiti_client should not be None here'
        client = cast(Graphiti, graphiti_client)

        # Directly use the input string - Parsing happens in the background task
        episode_body_str = episode_body
        logger.debug(f"Using provided episode_body string (length: {len(episode_body_str)})")

        # Define the episode processing function (captures current variables).
        # raise_on_error=True surfaces exceptions to the caller (sync path);
        # False preserves the legacy "log and swallow" behavior used by the
        # async queue worker.
        async def process_episode(raise_on_error: bool = False):
            logger.info(f"[BG Task - {group_id_str}] Starting processing for episode '{name}' (format: {format})")
            processed_body: Union[str, Dict, List] = episode_body_str  # Default to string

            try:
                if source_type == EpisodeType.json:
                    try:
                        logger.debug(f"[BG Task - {group_id_str}] Attempting to parse episode_body as JSON")
                        processed_body = json.loads(episode_body_str)
                        logger.debug(f"[BG Task - {group_id_str}] Successfully parsed JSON.")
                    except json.JSONDecodeError as json_err:
                        logger.error(f"[BG Task - {group_id_str}] Invalid JSON in episode_body for episode '{name}': {json_err}. Processing as text.")

                from entities import get_entities
                entities_to_use = get_entities()
                logger.info(f"Using all currently registered entities for episode processing: {list(entities_to_use.keys())}")

                await client.add_episode(
                    name=name,
                    episode_body=episode_body_str,
                    source=source_type,
                    source_description=source_description,
                    group_id=group_id_str,
                    uuid=uuid,
                    reference_time=datetime.now(timezone.utc),
                    entity_types=entities_to_use,
                )
                logger.info(f"Episode '{name}' added successfully to graph")

                # Community building moved to sleep.py phase_communities (nightly).
                # Per-episode community detection added 10-30s of LLM calls per write
                # for a layer none of the MCP search tools currently use. Building
                # nightly on the full graph also gives the algorithm a chance to
                # converge — repeated incremental runs were producing 0 communities.
                # Set BUILD_COMMUNITIES_PER_EPISODE=1 to restore old behavior if a
                # community-aware search recipe lands later.
                if os.environ.get('BUILD_COMMUNITIES_PER_EPISODE') == '1':
                    logger.info(f"Building communities after episode '{name}' (per-episode mode)")
                    await client.build_communities()

                logger.info(f"[BG Task - {group_id_str}] Successfully processed episode '{name}'")
            except ValidationError as ve:
                error_details = []
                for error in ve.errors():
                    loc = " -> ".join(map(str, error["loc"]))
                    msg = error["msg"]
                    inp = error.get("input", "N/A")
                    error_details.append(f"  Field: '{loc}', Input: {inp!r}, Error: {msg}")
                formatted_errors = "\n".join(error_details)
                logger.error(
                    f"[BG Task - {group_id_str}] Pydantic Validation Error processing episode '{name}':\n{formatted_errors}\n--- Traceback ---\n{traceback.format_exc()}"
                )
                if raise_on_error:
                    raise
            except Exception as e:
                logger.error(
                    f"[BG Task - {group_id_str}] Unexpected Error processing episode '{name}': {e}\n--- Traceback ---\n{traceback.format_exc()}"
                )
                if raise_on_error:
                    raise

        # --- SYNC PATH (default, durable, with 429 retry) ---
        if wait_for_completion:
            logger.debug(f"wait_for_completion=True — running process_episode inline for '{name}'")
            # Register in-flight for memory_health visibility. Stages are coarse:
            # 'extracting' (the heavy graphiti add_episode call) → 'verifying' (post-write Cypher probe).
            # Local import — `uuid` module is shadowed by the function's `uuid` parameter.
            import uuid as _uuid_mod
            op_id = _uuid_mod.uuid4().hex[:8]
            _register_in_flight(op_id, name, group_id_str, stage='extracting')

            # Imports for the exception mapper + retry classifier.
            from graphiti_core.llm_client.errors import (
                RateLimitError as GraphitiRateLimitError,
                RefusalError,
                EmptyResponseError,
            )
            try:
                from openai import (
                    RateLimitError as OpenAIRateLimitError,
                    AuthenticationError as OpenAIAuthError,
                    APIConnectionError,
                    APITimeoutError,
                    BadRequestError,
                    PermissionDeniedError,
                )
            except ImportError:
                OpenAIRateLimitError = OpenAIAuthError = APIConnectionError = None
                APITimeoutError = BadRequestError = PermissionDeniedError = None

            def _is_rate_limit(exc: Exception) -> bool:
                if isinstance(exc, GraphitiRateLimitError):
                    return True
                if OpenAIRateLimitError is not None and isinstance(exc, OpenAIRateLimitError):
                    return True
                return False

            # Retry rate-limit errors with exponential backoff. graphiti-core
            # explicitly does NOT retry RateLimitError (see openai_generic_client.py:173).
            # Cap at 3 retries (~3.5 min total wait) so MCP tool calls don't hang.
            max_rate_limit_retries = int(os.environ.get('ADD_EPISODE_RATE_LIMIT_RETRIES', '3'))
            backoff_schedule = [30, 60, 120]
            attempt = 0
            terminal_exception: Optional[Exception] = None
            while True:
                try:
                    await process_episode(raise_on_error=True)
                    terminal_exception = None
                    break
                except Exception as e:
                    if _is_rate_limit(e) and attempt < max_rate_limit_retries:
                        wait_s = backoff_schedule[min(attempt, len(backoff_schedule) - 1)]
                        logger.warning(
                            f"Rate limit hit on '{name}' (attempt {attempt + 1}/{max_rate_limit_retries + 1}). "
                            f"Sleeping {wait_s}s then retrying. Underlying: {e}"
                        )
                        await asyncio.sleep(wait_s)
                        attempt += 1
                        continue
                    terminal_exception = e
                    break

            if terminal_exception is not None:
                _clear_in_flight(op_id)
                e = terminal_exception
                # Map specific exception types to actionable error messages so the
                # caller knows whether to retry, fix env, restart Ollama, etc.
                if _is_rate_limit(e):
                    msg = (
                        f"LLM rate limit persisted across {attempt} retry attempts (~{sum(backoff_schedule[:attempt])}s wait). "
                        f"Check LogiQ dashboard for actual quota state. "
                        f"If dashboard is clear, check OPENAI_BASE_URL ({os.environ.get('OPENAI_BASE_URL', '<unset>')}) is correct. "
                        f"Underlying error: {e}"
                    )
                elif OpenAIAuthError and isinstance(e, OpenAIAuthError):
                    msg = (
                        f"LLM authentication failed (HTTP 401). OPENAI_API_KEY may be missing, "
                        f"expired, or rejected by the gateway. Underlying error: {e}"
                    )
                elif PermissionDeniedError and isinstance(e, PermissionDeniedError):
                    msg = f"LLM permission denied (HTTP 403): model '{config.model_name}' not allowed for this key. Underlying error: {e}"
                elif APITimeoutError and isinstance(e, APITimeoutError):
                    msg = f"LLM call timed out talking to {os.environ.get('OPENAI_BASE_URL', '<unset>')}. Underlying error: {e}"
                elif APIConnectionError and isinstance(e, APIConnectionError):
                    msg = (
                        f"LLM gateway unreachable at {os.environ.get('OPENAI_BASE_URL', '<unset>')}. "
                        f"Network down or proxy misconfigured. Underlying error: {e}"
                    )
                elif BadRequestError and isinstance(e, BadRequestError):
                    msg = f"LLM rejected request (HTTP 400) — likely model parameter mismatch or content too long. Underlying error: {e}"
                elif isinstance(e, RefusalError):
                    msg = f"LLM refused to extract entities from this content. Underlying error: {e}"
                elif isinstance(e, EmptyResponseError):
                    msg = f"LLM returned empty response (often a transient gateway issue). Underlying error: {e}"
                elif isinstance(e, ValidationError):
                    msg = (
                        f"LLM produced JSON that doesn't match the expected entity schema "
                        f"(stochastic gpt-4o-mini failure — usually transient, retry once). Underlying error: {e}"
                    )
                else:
                    # Check Ollama embedding failure heuristically (graphiti calls openai-compat
                    # client against http://localhost:11434/v1, so failures often look like httpx errors)
                    em_url = os.environ.get('EMBEDDING_BASE_URL', '')
                    err_str = str(e).lower()
                    if 'localhost:11434' in err_str or 'connection refused' in err_str or 'connection error' in err_str:
                        msg = (
                            f"Embedding call failed — is Ollama running on {em_url or 'localhost:11434'}? "
                            f"Try `pgrep ollama` or `ollama list`. Underlying error: {e}"
                        )
                    else:
                        msg = f"Episode '{name}' processing failed: {type(e).__name__}: {e}"

                logger.error(f"Synchronous add_episode failed for '{name}': {msg}")
                return {'error': msg}
            # Verify the write actually landed in Neo4j (defense-in-depth — even if
            # process_episode returned without raising, confirm the row exists).
            _update_in_flight_stage(op_id, 'verifying')
            try:
                verify = await client.driver.client.execute_query(
                    'MATCH (e:Episodic) WHERE e.name = $name AND e.group_id = $g '
                    'RETURN e.uuid AS uuid LIMIT 1',
                    parameters_={'name': name, 'g': group_id_str},
                )
                if not verify.records:
                    _clear_in_flight(op_id)
                    return {'error': f"Episode '{name}' did not write to graph despite no exception — check server logs for [BG Task - {group_id_str}] entries"}
                ep_uuid = verify.records[0]['uuid']
                # Store source_ref as a Neo4j property if provided
                if source_ref:
                    try:
                        await client.driver.client.execute_query(
                            'MATCH (e:Episodic {uuid: $uuid}) SET e.source_ref = $source_ref',
                            parameters_={'uuid': ep_uuid, 'source_ref': source_ref},
                        )
                    except Exception as sr_err:
                        logger.warning(f"source_ref write failed for '{name}': {sr_err}")
                _clear_in_flight(op_id)
                return {'message': f"Episode '{name}' added (durable, sync). uuid={ep_uuid}"}
            except Exception as e:
                _clear_in_flight(op_id)
                return {'error': f"Episode '{name}' write verification failed: {e}"}

        # --- ASYNC QUEUEING LOGIC (opt-in via wait_for_completion=False) ---
        logger.debug(f"Checking/Initializing queue for group_id: {group_id_str}")
        if group_id_str not in episode_queues:
            episode_queues[group_id_str] = asyncio.Queue()

        logger.debug(f"Adding process_episode to queue for group_id: {group_id_str}")
        await episode_queues[group_id_str].put(process_episode)

        logger.debug(f"Ensuring worker task exists for group_id: {group_id_str}")
        if not queue_workers.get(group_id_str, False):
            asyncio.create_task(process_episode_queue(group_id_str))

        logger.debug(f"Returning immediate 'queued' response for episode '{name}'")
        return {
            'message': f"Episode '{name}' queued (position {episode_queues[group_id_str].qsize()}). WARNING: in-memory queue, lost on server restart. Verify with memory_health."
        }
        # --- END ASYNC QUEUEING LOGIC ---

    except Exception as e:
        # This catches errors during the *initial* part (before queueing)
        error_msg = str(e)
        logger.error(f'Error queuing episode task for "{name}": {error_msg}')
        return {'error': f'Error queuing episode task: {error_msg}'}




@mcp.tool()
async def search_nodes(
    query: str,
    group_ids: Optional[list[str]] = None,
    max_nodes: int = 10,
    center_node_uuid: Optional[str] = None,
    entity: str = '',  # cursor seems to break with None
) -> Union[NodeSearchResponse, ErrorResponse]:
    """Search the Graphiti knowledge graph for relevant node summaries.
    These contain a summary of all of a node's relationships with other nodes.

    Note: entity is a single entity to filter results (permitted: "Preference", "Procedure").

    Args:
        query: The search query
        group_ids: Optional list of group IDs to filter results
        max_nodes: Maximum number of nodes to return (default: 10)
        center_node_uuid: Optional UUID of a node to center the search around
        entity: Optional single entity to filter results (permitted: "Preference", "Procedure")
    """
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti client not initialized')

    try:
        # Use the provided group_ids or fall back to the default from config if none provided
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )

        # Configure the search
        if center_node_uuid is not None:
            search_config = NODE_HYBRID_SEARCH_NODE_DISTANCE.model_copy(deep=True)
        else:
            search_config = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)
        search_config.limit = max_nodes

        filters = SearchFilters()
        if entity != '':
            filters.node_labels = [entity]

        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        # Perform the search using the _search method
        search_results = await client._search(
            query=query,
            config=search_config,
            group_ids=effective_group_ids,
            center_node_uuid=center_node_uuid,
            search_filter=filters,
        )

        if not search_results.nodes:
            return NodeSearchResponse(message='No relevant nodes found', nodes=[])

        # Filter soft-deleted nodes
        node_uuids = [n.uuid for n in search_results.nodes if n.uuid]
        deleted_uuids: set[str] = set()
        if node_uuids:
            d = await client.driver.client.execute_query(
                'MATCH (n:Entity) WHERE n.uuid IN $uuids AND n.deleted = true RETURN n.uuid AS uuid',
                parameters_={'uuids': node_uuids},
            )
            deleted_uuids = {rec['uuid'] for rec in d.records}
        live_nodes = [n for n in search_results.nodes if n.uuid not in deleted_uuids]

        # Format the node results
        formatted_nodes: list[NodeResult] = [
            {
                'uuid': node.uuid,
                'name': node.name,
                'summary': node.summary if hasattr(node, 'summary') else '',
                'labels': node.labels if hasattr(node, 'labels') else [],
                'group_id': node.group_id,
                'created_at': node.created_at.isoformat(),
                'attributes': node.attributes if hasattr(node, 'attributes') else {},
            }
            for node in live_nodes
        ]

        return NodeSearchResponse(message='Nodes retrieved successfully', nodes=formatted_nodes)
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error searching nodes: {error_msg}')
        return ErrorResponse(error=f'Error searching nodes: {error_msg}')


@mcp.tool()
async def search_facts(
    query: str,
    group_ids: Optional[list[str]] = None,
    max_facts: int = 10,
    center_node_uuid: Optional[str] = None,
) -> Union[FactSearchResponse, ErrorResponse]:
    """Search the Graphiti knowledge graph for relevant facts.

    Args:
        query: The search query
        group_ids: Optional list of group IDs to filter results
        max_facts: Maximum number of facts to return (default: 10)
        center_node_uuid: Optional UUID of a node to center the search around
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        # Use the provided group_ids or fall back to the default from config if none provided
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )

        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        # Over-fetch to compensate for soft-delete filter losses
        relevant_edges = await client.search(
            group_ids=effective_group_ids,
            query=query,
            num_results=max_facts * 2,
            center_node_uuid=center_node_uuid,
        )

        if not relevant_edges:
            return {'message': 'No relevant facts found', 'facts': []}

        # Filter soft-deleted edges
        edge_uuids = [e.uuid for e in relevant_edges if e.uuid]
        deleted_uuids: set[str] = set()
        if edge_uuids:
            d = await client.driver.client.execute_query(
                'MATCH ()-[e:RELATES_TO]->() WHERE e.uuid IN $uuids AND e.deleted = true RETURN e.uuid AS uuid',
                parameters_={'uuids': edge_uuids},
            )
            deleted_uuids = {rec['uuid'] for rec in d.records}
        live_edges = [e for e in relevant_edges if e.uuid not in deleted_uuids][:max_facts]

        facts = [format_fact_result(edge) for edge in live_edges]
        return {'message': 'Facts retrieved successfully', 'facts': facts}
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error searching facts: {error_msg}')
        return {'error': f'Error searching facts: {error_msg}'}


# ── Search-quality helpers (mirror of benchmark.py) ──────────────────────────
# Toggle via env. Default OFF — see benchmark.py header comment for measured impact.
# Tested 2026-04-21: rerank via LogiQ gpt-4o-mini caused -6.8pts on benchmark
# (latency 100→0, keyword 100→84) due to UUID leak + LogiQ slow prompt latency.
# Code retained for opt-in with local LLM rerank backend.

USE_QUERY_EXPANSION = os.environ.get('SEARCH_QUERY_EXPANSION', '0') == '1'
USE_LLM_RERANK = os.environ.get('SEARCH_LLM_RERANK', '0') == '1'

_QUERY_EXPANSION_CACHE: dict[str, list[str]] = {}


async def _expand_query(query: str, llm_client, n_variants: int = 2, timeout: float = 8.0) -> list[str]:
    """Generate paraphrased query variants. Returns [original, v1, v2, ...]."""
    if query in _QUERY_EXPANSION_CACHE:
        return _QUERY_EXPANSION_CACHE[query]
    prompt = (
        f'Paraphrase this technical search query in {n_variants} different ways. '
        f'Use synonyms and alternative terminology while preserving meaning. '
        f'Return JSON only: {{"variants": ["...", "..."]}}.\n\nQuery: "{query}"'
    )
    variants = [query]
    try:
        from graphiti_core.prompts.models import Message
        resp = await asyncio.wait_for(
            llm_client.generate_response(messages=[Message(role='user', content=prompt)]),
            timeout=timeout,
        )
        parsed = resp if isinstance(resp, dict) else json.loads(resp)
        for v in (parsed.get('variants') or [])[:n_variants]:
            if isinstance(v, str) and v.strip() and v.strip() != query:
                variants.append(v.strip())
    except Exception as e:
        logger.debug(f'_expand_query failed ({type(e).__name__}: {e}); using original only')
    _QUERY_EXPANSION_CACHE[query] = variants
    return variants


async def _llm_rerank(
    query: str,
    candidates: list[tuple[str, str]],
    llm_client,
    timeout: float = 12.0,
) -> list[int]:
    """Return reranked indices into candidates list. Empty list = use original order."""
    if len(candidates) < 2:
        return list(range(len(candidates)))
    items_str = '\n'.join(f'{i}. {(text or "")[:250]}' for i, (_, text) in enumerate(candidates))
    prompt = (
        f'Rank these {len(candidates)} search results by relevance to query "{query}". '
        f'Return JSON only: {{"order": [<index>, <index>, ...]}} listing all indices in best-first order.\n\n'
        f'Results:\n{items_str}'
    )
    try:
        from graphiti_core.prompts.models import Message
        resp = await asyncio.wait_for(
            llm_client.generate_response(messages=[Message(role='user', content=prompt)]),
            timeout=timeout,
        )
        parsed = resp if isinstance(resp, dict) else json.loads(resp)
        order = parsed.get('order', [])
        seen = set()
        out = []
        for idx in order:
            if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                out.append(idx)
                seen.add(idx)
        for i in range(len(candidates)):
            if i not in seen:
                out.append(i)
        return out
    except Exception as e:
        logger.warning(f'_llm_rerank failed ({type(e).__name__}: {e}); using original order')
        return list(range(len(candidates)))


async def _fetch_source_refs(client: Graphiti, uuids: list[str]) -> dict[str, str]:
    """Batch-fetch source_ref properties from Neo4j for the given episode UUIDs."""
    if not uuids:
        return {}
    try:
        result = await client.driver.client.execute_query(
            'MATCH (e:Episodic) WHERE e.uuid IN $uuids AND e.source_ref IS NOT NULL '
            'RETURN e.uuid AS uuid, e.source_ref AS source_ref',
            parameters_={'uuids': uuids},
        )
        return {rec['uuid']: rec['source_ref'] for rec in result.records}
    except Exception:
        return {}


@mcp.tool()
async def memory_search(
    query: str,
    group_ids: Optional[list[str]] = None,
    num_results: int = 10,
) -> dict:
    """Search long-term memory using full hybrid search across all graph layers.

    Returns facts (relationship edges), entity summaries, and relevant episodes
    combined via Reciprocal Rank Fusion. Use this as the primary memory recall tool.

    Pipeline (when env-enabled):
      1. expand query → variants via cheap LLM
      2. parallel hybrid search across variants, merge candidates by uuid
      3. negation rerank
      4. LLM rerank top combined candidates

    Args:
        query: Natural language search query
        group_ids: Optional list of group IDs to scope the search
        num_results: Maximum results per layer (default: 10)
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        client = cast(Graphiti, graphiti_client)
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )

        search_config = COMBINED_HYBRID_SEARCH_RRF.model_copy(deep=True)
        # Widen retrieval so rerank has more candidates
        search_config.limit = max(num_results * 2, 10)

        # Step 1: query expansion
        llm_for_aux = getattr(client, 'llm_client', None)
        if USE_QUERY_EXPANSION and llm_for_aux is not None:
            variants = await _expand_query(query, llm_for_aux)
        else:
            variants = [query]

        # Step 2: parallel searches across variants, merge nodes/edges/episodes by uuid
        search_results = await asyncio.gather(*[
            client.search_(query=v, config=search_config, group_ids=effective_group_ids)
            for v in variants
        ])
        seen_n, seen_e, seen_ep = set(), set(), set()
        merged_nodes, merged_edges, merged_eps = [], [], []
        for res in search_results:
            for n in (res.nodes or []):
                if n.uuid and n.uuid not in seen_n:
                    seen_n.add(n.uuid); merged_nodes.append(n)
            for e in (res.edges or []):
                if e.uuid and e.uuid not in seen_e:
                    seen_e.add(e.uuid); merged_edges.append(e)
            for ep in (res.episodes or []):
                if ep.uuid and ep.uuid not in seen_ep:
                    seen_ep.add(ep.uuid); merged_eps.append(ep)

        results = search_results[0]
        results.nodes = merged_nodes
        results.edges = merged_edges
        results.episodes = merged_eps

        # Filter soft-deleted entities + edges. Graphiti's search_() does NOT apply
        # the deleted=true filter natively, so memory_forget(mode='soft') has no
        # effect on subsequent search results without this post-filter.
        deleted_node_uuids: set[str] = set()
        deleted_edge_uuids: set[str] = set()
        if results.nodes:
            node_uuids = [n.uuid for n in results.nodes if n.uuid]
            if node_uuids:
                d = await client.driver.client.execute_query(
                    'MATCH (n:Entity) WHERE n.uuid IN $uuids AND n.deleted = true RETURN n.uuid AS uuid',
                    parameters_={'uuids': node_uuids},
                )
                deleted_node_uuids = {rec['uuid'] for rec in d.records}
        if results.edges:
            edge_uuids = [e.uuid for e in results.edges if e.uuid]
            if edge_uuids:
                d = await client.driver.client.execute_query(
                    'MATCH ()-[e:RELATES_TO]->() WHERE e.uuid IN $uuids AND e.deleted = true RETURN e.uuid AS uuid',
                    parameters_={'uuids': edge_uuids},
                )
                deleted_edge_uuids = {rec['uuid'] for rec in d.records}

        live_edges = [e for e in (results.edges or []) if e.uuid not in deleted_edge_uuids][:num_results]
        live_nodes = [n for n in (results.nodes or []) if n.uuid not in deleted_node_uuids][:num_results]
        live_episodes = (results.episodes or [])[:num_results]

        # Negation-aware rerank — demote results whose negation polarity mismatches query.
        # Embedding cosine treats "Pierre never contacted X" as similar to "Pierre works with X"
        # because vocabulary overlaps; this restores polarity signal.
        import re as _re_neg
        _NEG_TERMS = ['never', 'no engineering', 'no involvement', 'no longer', 'not involved',
                      'rejected', 'declined', 'dropped', 'discontinued', 'obsolete',
                      'never contacted', 'no contact', 'no relationship']
        def _has_neg(text: str) -> bool:
            if not text: return False
            t = text.lower()
            return any(term in t for term in _NEG_TERMS)
        q_neg = _has_neg(query)
        def _rerank(items, get_text):
            aligned, mis = [], []
            for it in items:
                if _has_neg(get_text(it)) == q_neg:
                    aligned.append(it)
                else:
                    mis.append(it)
            return aligned + mis
        live_episodes = _rerank(live_episodes, lambda e: e.content or '')
        live_nodes = _rerank(live_nodes, lambda n: (n.summary or '') + ' ' + (n.name or ''))
        live_edges = _rerank(live_edges, lambda e: e.fact or '')

        # Step 4.5: compute top-1 cosine score on episodes — used as rerank gate.
        # Skips expensive LLM rerank when query is "easy" (high cosine match).
        rerank_threshold = float(os.environ.get('SEARCH_RERANK_THRESHOLD', '0.6'))
        top_cosine = 1.0  # default high so rerank skipped if computation fails
        try:
            qvec = await client.embedder.create(query)
            cypher_groups = effective_group_ids if effective_group_ids else None
            params = {'qv': qvec}
            where_g = ''
            if cypher_groups:
                where_g = 'AND e.group_id IN $g '
                params['g'] = cypher_groups
            top_q = await client.driver.client.execute_query(
                f'MATCH (e:Episodic) WHERE e.embedding IS NOT NULL {where_g}'
                'WITH e, vector.similarity.cosine(e.embedding, $qv) AS score '
                'WHERE score IS NOT NULL '
                'RETURN score ORDER BY score DESC LIMIT 1',
                parameters_=params,
            )
            if top_q.records:
                top_cosine = float(top_q.records[0]['score'] or 0.0)
        except Exception as _e:
            logger.debug(f'top_cosine probe failed ({_e}); rerank will run')
            top_cosine = 0.0  # force rerank if probe broken

        # Step 5: conditional LLM rerank — only when top cosine below threshold
        if USE_LLM_RERANK and llm_for_aux is not None and top_cosine < rerank_threshold:
            cand_meta: list[tuple[str, str, int]] = []  # (text, kind, original_index)
            for i, ep in enumerate(live_episodes[:4]):
                cand_meta.append(((ep.content or ep.name or '')[:500], 'ep', i))
            for i, e in enumerate(live_edges[:4]):
                cand_meta.append((e.fact or '', 'ed', i))
            for i, n in enumerate(live_nodes[:4]):
                cand_meta.append((((n.name or '') + ' — ' + (n.summary or '')).strip(' —'), 'nd', i))
            cand_pairs = [(f'{kind}{i}', text) for text, kind, i in cand_meta]
            if len(cand_pairs) >= 2:
                order = await _llm_rerank(query, cand_pairs, llm_for_aux)
                # Reorder each list by the global rank
                ep_rank = {i: rank for rank, (text, kind, i) in
                           enumerate([cand_meta[idx] for idx in order]) if kind == 'ep'}
                ed_rank = {i: rank for rank, (text, kind, i) in
                           enumerate([cand_meta[idx] for idx in order]) if kind == 'ed'}
                nd_rank = {i: rank for rank, (text, kind, i) in
                           enumerate([cand_meta[idx] for idx in order]) if kind == 'nd'}
                # Stable-sort each list: items in rank table first by rank, others keep original order
                live_episodes = sorted(live_episodes, key=lambda x:
                    (0, ep_rank[live_episodes.index(x)]) if live_episodes.index(x) in ep_rank else (1, live_episodes.index(x)))
                live_edges = sorted(live_edges, key=lambda x:
                    (0, ed_rank[live_edges.index(x)]) if live_edges.index(x) in ed_rank else (1, live_edges.index(x)))
                live_nodes = sorted(live_nodes, key=lambda x:
                    (0, nd_rank[live_nodes.index(x)]) if live_nodes.index(x) in nd_rank else (1, live_nodes.index(x)))

        facts = [
            {'fact': e.fact, 'relation': e.name, 'valid_at': e.valid_at.isoformat() if e.valid_at else None}
            for e in live_edges
        ]
        entities = [
            {'name': n.name, 'summary': n.summary, 'labels': n.labels}
            for n in live_nodes
        ]
        ep_uuids = [ep.uuid for ep in live_episodes if ep.uuid]
        source_refs = await _fetch_source_refs(client, ep_uuids)
        episodes = [
            {
                'name': ep.name,
                'content': (ep.content or '')[:300],
                **({'source_ref': source_refs[ep.uuid]} if ep.uuid in source_refs else {}),
            }
            for ep in live_episodes
        ]

        return {
            'facts': facts,
            'entities': entities,
            'episodes': episodes,
            'total': len(facts) + len(entities) + len(episodes),
            'deleted_filtered': len(deleted_node_uuids) + len(deleted_edge_uuids),
        }
    except Exception as e:
        logger.error(f'Error in memory_search: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_temporal_query(
    query: str,
    time_start: Optional[str] = None,
    time_end: Optional[str] = None,
    entity_type: Optional[str] = None,
    group_ids: Optional[list[str]] = None,
    max_results: int = 10,
) -> dict:
    """Query memories within a time range. Supports bi-temporal queries.

    "What did I decide about X last month?" or "What was true on March 3rd?"
    Returns results with t_valid/t_invalid timestamps.

    Args:
        query: Natural language search query
        time_start: ISO datetime string or None for no lower bound (e.g. "2026-03-01T00:00:00Z")
        time_end: ISO datetime string or None for no upper bound
        entity_type: Optional label filter e.g. "Decision", "Finding", "Contact"
        group_ids: Optional group ID scope
        max_results: Maximum results (default: 10)
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        client = cast(Graphiti, graphiti_client)
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )

        # Build time filter clause
        time_clauses = []
        params: dict = {'group_id': effective_group_ids[0] if effective_group_ids else None}

        if time_start:
            time_clauses.append('n.created_at >= datetime($time_start)')
            params['time_start'] = time_start
        if time_end:
            time_clauses.append('n.created_at <= datetime($time_end)')
            params['time_end'] = time_end

        label_clause = f':{entity_type}' if entity_type else ''
        where_parts = ['n:Entity']
        if params['group_id']:
            where_parts.append('n.group_id = $group_id')
        where_parts.extend(time_clauses)
        where_clause = 'WHERE ' + ' AND '.join(where_parts)

        # Filter soft-deleted entities — Graphiti's deleted=true flag set by memory_forget
        where_parts.append('(n.deleted IS NULL OR n.deleted = false)')
        where_clause = 'WHERE ' + ' AND '.join(where_parts)
        cypher = f"""
            MATCH (n{label_clause})
            {where_clause}
            RETURN n.uuid AS uuid, n.name AS name, n.summary AS summary,
                   labels(n) AS labels, n.created_at AS created_at
            ORDER BY n.created_at DESC
            LIMIT {max_results}
        """

        result = await client.driver.client.execute_query(cypher, parameters_=params)
        rows = result.records

        # Also do a semantic search filtered by time using memory_search and post-filter
        search_config = COMBINED_HYBRID_SEARCH_RRF.model_copy(deep=True)
        search_config.limit = max_results * 2
        semantic = await client.search_(query=query, config=search_config, group_ids=effective_group_ids)

        # Filter semantic edges by time
        filtered_facts = []
        for edge in (semantic.edges or []):
            if time_start and edge.valid_at and edge.valid_at.isoformat() < time_start:
                continue
            if time_end and edge.valid_at and edge.valid_at.isoformat() > time_end:
                continue
            filtered_facts.append({
                'fact': edge.fact,
                'relation': edge.name,
                'valid_at': edge.valid_at.isoformat() if edge.valid_at else None,
            })

        entities = [
            {
                'uuid': r['uuid'],
                'name': r['name'],
                'summary': r['summary'],
                'labels': [l for l in r['labels'] if l != 'Entity'],
                'created_at': r['created_at'].isoformat() if r['created_at'] else None,
            }
            for r in rows
        ]

        return {
            'query': query,
            'time_range': {'start': time_start, 'end': time_end},
            'entities': entities,
            'facts': filtered_facts[:max_results],
        }
    except Exception as e:
        logger.error(f'Error in memory_temporal_query: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_entity_query(
    entity_name: str,
    entity_type: Optional[str] = None,
    include_related: bool = True,
    group_ids: Optional[list[str]] = None,
    max_related: int = 20,
) -> dict:
    """Retrieve all memories linked to a specific entity. 'Everything about Dave from TI.'

    Finds the entity by name (exact then fuzzy), returns the entity node plus
    all connected edges and 1-hop related entities.

    Args:
        entity_name: Entity name or alias to look up
        entity_type: Optional label filter e.g. "Contact", "Component", "Decision"
        include_related: Include connected entities and facts (default: True)
        group_ids: Optional group ID scope
        max_related: Max connected items to return (default: 20)
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        client = cast(Graphiti, graphiti_client)
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )
        group_id = effective_group_ids[0] if effective_group_ids else None

        # 1. Exact match by name
        label_clause = f':{entity_type}' if entity_type else ':Entity'
        params: dict = {'name': entity_name}
        if group_id:
            params['group_id'] = group_id

        group_filter = 'AND n.group_id = $group_id' if group_id else ''
        # Filter soft-deleted entities
        exact_result = await client.driver.client.execute_query(
            f'MATCH (n{label_clause}) WHERE n.name = $name {group_filter} '
            f'AND (n.deleted IS NULL OR n.deleted = false) RETURN n LIMIT 1',
            parameters_=params,
        )

        # 2. Fuzzy fallback via semantic search
        if not exact_result.records:
            search_config = COMBINED_HYBRID_SEARCH_RRF.model_copy(deep=True)
            search_config.limit = 6
            sr = await client.search_(query=entity_name, config=search_config, group_ids=effective_group_ids)
            # Filter soft-deleted from semantic results too
            live_nodes = []
            if sr.nodes:
                ck = await client.driver.client.execute_query(
                    'MATCH (n:Entity) WHERE n.uuid IN $uuids AND n.deleted = true RETURN n.uuid AS uuid',
                    parameters_={'uuids': [n.uuid for n in sr.nodes if n.uuid]},
                )
                deleted_uuids = {rec['uuid'] for rec in ck.records}
                live_nodes = [n for n in sr.nodes if n.uuid not in deleted_uuids]
            if not live_nodes:
                return {'error': f'Entity "{entity_name}" not found'}
            node = live_nodes[0]
            node_uuid = node.uuid
            node_name = node.name
            node_summary = node.summary
            node_labels = [l for l in node.labels if l != 'Entity']
        else:
            rec = exact_result.records[0]['n']
            node_uuid = rec['uuid']
            node_name = rec['name']
            node_summary = rec.get('summary', '')
            node_labels = [l for l in dict(rec).get('labels', []) if l != 'Entity']

        entity_info = {
            'uuid': node_uuid,
            'name': node_name,
            'summary': node_summary,
            'type': node_labels[0] if node_labels else 'Entity',
        }

        if not include_related:
            return {'entity': entity_info, 'relationships': []}

        # 3. BFS 1-hop: get all edges connected to this node — exclude soft-deleted
        rel_result = await client.driver.client.execute_query(
            """
            MATCH (n:Entity {uuid: $uuid})-[r:RELATES_TO]->(m:Entity)
            WHERE (r.deleted IS NULL OR r.deleted = false)
              AND (m.deleted IS NULL OR m.deleted = false)
            RETURN r.fact AS fact, r.name AS relation, r.valid_at AS valid_at,
                   m.name AS target_name, m.uuid AS target_uuid, labels(m) AS target_labels
            UNION
            MATCH (n:Entity {uuid: $uuid})<-[r:RELATES_TO]-(m:Entity)
            WHERE (r.deleted IS NULL OR r.deleted = false)
              AND (m.deleted IS NULL OR m.deleted = false)
            RETURN r.fact AS fact, r.name AS relation, r.valid_at AS valid_at,
                   m.name AS target_name, m.uuid AS target_uuid, labels(m) AS target_labels
            """,
            parameters_={'uuid': node_uuid},
        )

        relationships = [
            {
                'fact': r['fact'],
                'relation': r['relation'],
                'target': r['target_name'],
                'valid_at': r['valid_at'].isoformat() if r['valid_at'] else None,
                'target_type': next((l for l in (r['target_labels'] or []) if l != 'Entity'), 'Entity'),
            }
            for r in rel_result.records[:max_related]
        ]

        return {'entity': entity_info, 'relationships': relationships}
    except Exception as e:
        logger.error(f'Error in memory_entity_query: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_health() -> dict:
    """Health check for the memory system. Returns:

    - `in_flight`: list of currently-running add_episode operations (coarse stage,
      age in seconds). Use this to tell "still working" from "stuck" — sync writes
      legitimately take 25-60s. If age > 120s the call may be hung.
    - `graph`: total node/edge counts.
    - `groups`: per-group_id node breakdown so you can see project isolation.
    - `services`: status of each upstream the memory system depends on
      (Neo4j, Ollama embedder, LLM gateway).
    - `last_sleep`: most recent SleepDigest summary (date + counts).
    - `last_episode`: timestamp of the most recently added episode.
    - `query_latency_ms`: how long this health check itself took on Neo4j.
    """
    import time
    import datetime as _dt
    global graphiti_client

    response: dict = {}

    # In-flight operations — included even if Neo4j is down so callers can
    # tell whether ongoing work is at risk.
    now_mono = time.monotonic()
    response['in_flight'] = [
        {
            'op_id': op_id,
            'episode_name': info['episode_name'],
            'group_id': info['group_id'],
            'stage': info['stage'],
            'started_at': info['started_at'],
            'age_seconds': round(now_mono - info['started_monotonic'], 1),
        }
        for op_id, info in IN_FLIGHT_OPERATIONS.items()
    ]

    if graphiti_client is None:
        response['services'] = {'neo4j': 'unknown', 'ollama': 'unknown', 'llm_gateway': 'unknown'}
        response['error'] = 'Graphiti client not initialized'
        return response

    client = cast(Graphiti, graphiti_client)

    # Service probes — kept short so memory_health stays cheap.
    services: dict = {}

    # Neo4j: piggyback on the main query block below; assume up unless that throws
    services['neo4j'] = 'unknown'

    # Ollama: HTTP probe to the configured embedder endpoint (only when local)
    if config.embedding_provider == 'local':
        ollama_url = (config.embedding_base_url or 'http://localhost:11434/v1').rstrip('/v1')
        try:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=2.0) as _cli:
                r = await _cli.get(f"{ollama_url}/api/tags")
                if r.status_code == 200:
                    models = [m.get('name') for m in r.json().get('models', [])]
                    services['ollama'] = {
                        'status': 'up',
                        'url': ollama_url,
                        'embedding_model_loaded': config.embedding_model in models,
                        'available_models': len(models),
                    }
                else:
                    services['ollama'] = {'status': 'error', 'http_status': r.status_code, 'url': ollama_url}
        except Exception as _e:
            services['ollama'] = {'status': 'down', 'error': str(_e)[:100], 'url': ollama_url}
    else:
        services['ollama'] = {'status': 'not-applicable', 'note': 'EMBEDDING_PROVIDER != local'}

    # LLM gateway: don't actually call it (too expensive). Just report config.
    services['llm_gateway'] = {
        'provider': config.llm_provider,
        'model': config.model_name,
        'base_url': config.openai_base_url if config.llm_provider == 'openai' else config.anthropic_base_url,
    }

    try:
        t0 = time.monotonic()
        result = await client.driver.client.execute_query(
            """
            MATCH (ep:Episodic) WITH count(ep) AS episodes
            MATCH (en:Entity)   WITH episodes, count(en) AS entities
            MATCH ()-[r:RELATES_TO]->() RETURN episodes, entities, count(r) AS edges
            """,
            parameters_={},
        )
        latency_ms = int((time.monotonic() - t0) * 1000)

        if result.records:
            r = result.records[0]
            graph = {
                'episodes': r['episodes'],
                'entities': r['entities'],
                'edges': r['edges'],
            }
        else:
            graph = {'episodes': 0, 'entities': 0, 'edges': 0}

        # Per-group breakdown (entities + episodes). Helps diagnose whether
        # writes are landing in the expected group_id.
        groups_q = await client.driver.client.execute_query(
            """
            MATCH (n) WHERE n.group_id IS NOT NULL
            RETURN n.group_id AS group_id, labels(n)[0] AS label, count(n) AS cnt
            ORDER BY group_id, label
            """,
            parameters_={},
        )
        groups: dict[str, dict[str, int]] = {}
        for rec in groups_q.records:
            g = rec['group_id']
            if g not in groups:
                groups[g] = {}
            groups[g][rec['label']] = rec['cnt']

        # Last episode timestamp
        last_ep = await client.driver.client.execute_query(
            "MATCH (n:Episodic) RETURN n.created_at AS ts ORDER BY n.created_at DESC LIMIT 1",
            parameters_={},
        )
        last_episode = (
            last_ep.records[0]['ts'].isoformat()
            if last_ep.records and last_ep.records[0]['ts']
            else None
        )

        # Last SleepDigest (written by sleep.py phase_digest)
        sleep_q = await client.driver.client.execute_query(
            """
            MATCH (d:SleepDigest)
            RETURN d.date AS date, d.summary AS summary, d.entities AS entities,
                   d.episodes AS episodes, d.edges AS edges, d.archived AS archived,
                   d.updated_at AS updated_at
            ORDER BY d.updated_at DESC LIMIT 1
            """,
            parameters_={},
        )
        last_sleep: Optional[dict] = None
        if sleep_q.records:
            sr = sleep_q.records[0]
            last_sleep = {
                'date': sr['date'],
                'summary': sr['summary'],
                'entities': sr['entities'],
                'episodes': sr['episodes'],
                'edges': sr['edges'],
                'archived': sr['archived'],
                'updated_at': sr['updated_at'].isoformat() if sr['updated_at'] else None,
            }

        services['neo4j'] = {'status': 'up', 'query_latency_ms': latency_ms}

        response.update({
            'graph': graph,
            'groups': groups,
            'last_episode': last_episode,
            'last_sleep': last_sleep,
            'services': services,
            'query_latency_ms': latency_ms,
        })
        return response
    except Exception as e:
        services['neo4j'] = {'status': 'error', 'error': str(e)[:200]}
        response.update({
            'services': services,
            'error': str(e),
        })
        return response


@mcp.tool()
async def memory_forget(
    target: str,
    mode: str = 'soft',
    group_ids: Optional[list[str]] = None,
) -> dict:
    """Forget a specific memory, entity, or topic.

    Soft delete archives the entity (sets a deleted flag, recoverable).
    Hard delete permanently removes the entity and its orphaned edges.

    Args:
        target: Entity name or topic to forget (fuzzy matched if no exact match)
        mode: "soft" (archive, recoverable) or "hard" (permanent)
        group_ids: Optional group ID scope
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}
    if mode not in ('soft', 'hard'):
        return {'error': 'mode must be "soft" or "hard"'}

    try:
        client = cast(Graphiti, graphiti_client)
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )
        group_id = effective_group_ids[0] if effective_group_ids else None
        group_filter = 'AND n.group_id = $group_id' if group_id else ''
        params: dict = {'name': target}
        if group_id:
            params['group_id'] = group_id

        # Find entity by exact name
        result = await client.driver.client.execute_query(
            f'MATCH (n:Entity) WHERE n.name = $name {group_filter} RETURN n.uuid AS uuid, n.name AS name LIMIT 1',
            parameters_=params,
        )

        # Fuzzy fallback: search_nodes for closest match (no embedding needed)
        if not result.records:
            fuzzy = await client.driver.client.execute_query(
                f'MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($name) {group_filter} '
                'RETURN n.uuid AS uuid, n.name AS name LIMIT 1',
                parameters_=params,
            )
            if not fuzzy.records:
                return {'error': f'Entity "{target}" not found'}
            result = fuzzy

        rec = result.records[0]
        uuid = rec['uuid']
        name = rec['name']

        if mode == 'soft':
            await client.driver.client.execute_query(
                'MATCH (n:Entity {uuid: $uuid}) SET n.deleted = true, n.deleted_at = datetime()',
                parameters_={'uuid': uuid},
            )
            # Soft-delete connected edges too
            edge_result = await client.driver.client.execute_query(
                'MATCH ()-[r:RELATES_TO]->() WHERE r.source_node_uuid = $uuid OR r.target_node_uuid = $uuid '
                'SET r.deleted = true RETURN count(r) AS cnt',
                parameters_={'uuid': uuid},
            )
            edge_cnt = edge_result.records[0]['cnt'] if edge_result.records else 0
            return {
                'status': 'soft_deleted',
                'entity': name,
                'uuid': uuid,
                'edges_archived': edge_cnt,
                'recoverable': True,
            }
        else:  # hard
            # Count and remove orphaned edges first
            edge_result = await client.driver.client.execute_query(
                'MATCH ()-[r:RELATES_TO]->() WHERE r.source_node_uuid = $uuid OR r.target_node_uuid = $uuid '
                'DELETE r RETURN count(r) AS cnt',
                parameters_={'uuid': uuid},
            )
            edge_cnt = edge_result.records[0]['cnt'] if edge_result.records else 0
            await client.driver.client.execute_query(
                'MATCH (n:Entity {uuid: $uuid}) DETACH DELETE n',
                parameters_={'uuid': uuid},
            )
            return {
                'status': 'hard_deleted',
                'entity': name,
                'uuid': uuid,
                'edges_removed': edge_cnt,
                'recoverable': False,
            }
    except Exception as e:
        logger.error(f'Error in memory_forget: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_check_contradiction(
    entity_name: str,
    new_fact: str,
    group_ids: Optional[list[str]] = None,
) -> dict:
    """Check if a new fact about an entity conflicts with existing stored memories.

    Call this BEFORE add_episode when correcting or updating information.
    Non-blocking — returns potential conflicts for agent review. Does not prevent storage.

    Returns: list of potentially conflicting episodes with timestamps.
    Empty list means no known conflicts found (does not guarantee no conflict).
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        client = cast(Graphiti, graphiti_client)
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )
        group_id = effective_group_ids[0] if effective_group_ids else None
        group_filter = 'AND e.group_id = $group_id' if group_id else ''
        params: dict = {'name': entity_name}
        if group_id:
            params['group_id'] = group_id

        # Find all episodes mentioning this entity (Episodic -[MENTIONS]-> Entity)
        result = await client.driver.client.execute_query(
            f'MATCH (e:Episodic)-[:MENTIONS]->(n:Entity) '
            f'WHERE n.name = $name {group_filter.replace("e.group_id", "n.group_id")} '
            'RETURN e.uuid AS uuid, e.name AS ep_name, e.content AS content, '
            'e.created_at AS created_at, e.source_description AS source '
            'ORDER BY e.created_at DESC LIMIT 10',
            parameters_=params,
        )

        if not result.records:
            # Fallback: fuzzy entity match
            fuzzy = await client.driver.client.execute_query(
                f'MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($name) {group_filter.replace("e.group_id", "n.group_id")} '
                'RETURN n.uuid AS uuid, n.name AS name LIMIT 3',
                parameters_=params,
            )
            if not fuzzy.records:
                return {
                    'entity': entity_name,
                    'conflicts': [],
                    'note': 'Entity not found in graph — no prior facts to conflict with.',
                }
            # Try episode lookup for each matched entity
            all_eps = []
            for frec in fuzzy.records:
                ep_result = await client.driver.client.execute_query(
                    'MATCH (e:Episodic)-[:MENTIONS]->(n:Entity {uuid: $uuid}) '
                    'RETURN e.uuid AS uuid, e.name AS ep_name, e.content AS content, '
                    'e.created_at AS created_at, e.source_description AS source '
                    'ORDER BY e.created_at DESC LIMIT 5',
                    parameters_={'uuid': frec['uuid']},
                )
                all_eps.extend(ep_result.records)
            result_records = all_eps[:10]
        else:
            result_records = result.records

        # Simple contradiction heuristics (keyword-based, word-boundary safe)
        NEGATION_PAIRS = [
            ({'yes', 'true', 'confirmed', 'approved', 'selected', 'chose', 'works', 'pass'},
             {'no', 'false', 'rejected', 'declined', 'dropped', 'fails', 'broken', 'fail'}),
            ({'available', 'in stock', 'active'}, {'obsolete', 'discontinued', 'out of stock', 'eol'}),
            ({'approved', 'qualified'}, {'not approved', 'not qualified', 'rejected'}),
        ]

        import re as _re_neg
        def _has_word(text: str, word: str) -> bool:
            return _re_neg.search(r'\b' + _re_neg.escape(word) + r'\b', text, _re_neg.IGNORECASE) is not None

        new_lower = new_fact.lower()
        conflicts = []

        for rec in result_records:
            content = rec.get('content') or rec.get('ep_name') or ''
            if not content:
                continue
            content_lower = content.lower()

            conflict_reason = None
            # Check negation pairs — whole-word match avoids "no" in "noise"
            for pos_set, neg_set in NEGATION_PAIRS:
                new_positive = any(_has_word(new_lower, w) for w in pos_set)
                new_negative = any(_has_word(new_lower, w) for w in neg_set)
                stored_positive = any(_has_word(content_lower, w) for w in pos_set)
                stored_negative = any(_has_word(content_lower, w) for w in neg_set)
                if (new_positive and stored_negative) or (new_negative and stored_positive):
                    conflict_reason = 'opposing sentiment detected'
                    break

            # Check numeric value conflicts (e.g. "5V" vs "12V", "100mA" vs "500mA")
            import re as _re
            new_nums = set(_re.findall(r'\b\d+\.?\d*\s*(?:V|mV|A|mA|W|mW|MHz|kHz|nF|pF|uF|ohm|k|M)\b', new_fact, _re.IGNORECASE))
            old_nums = set(_re.findall(r'\b\d+\.?\d*\s*(?:V|mV|A|mA|W|mW|MHz|kHz|nF|pF|uF|ohm|k|M)\b', content, _re.IGNORECASE))
            if new_nums and old_nums and new_nums != old_nums:
                # Only flag if the values share a unit type (e.g. both voltages)
                def units(nums):
                    return {_re.sub(r'[\d\.\s]', '', n).strip().lower() for n in nums}
                if units(new_nums) & units(old_nums):
                    conflict_reason = f'numeric conflict: new={new_nums}, stored={old_nums}'

            if conflict_reason:
                conflicts.append({
                    'episode_uuid': rec.get('uuid'),
                    'episode_name': rec.get('ep_name'),
                    'stored_content_excerpt': content[:200],
                    'created_at': str(rec.get('created_at', '')),
                    'source': rec.get('source', ''),
                    'conflict_reason': conflict_reason,
                })

        return {
            'entity': entity_name,
            'episodes_checked': len(result_records),
            'conflicts': conflicts,
            'conflict_count': len(conflicts),
            'note': (
                'Review conflicts before storing. Use add_episode with "Supersedes prior belief: [old fact]" to correct.'
                if conflicts else
                'No obvious conflicts detected in stored episodes.'
            ),
        }
    except Exception as e:
        logger.error(f'Error in memory_check_contradiction: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_resolve_component(
    identifier: str,
    identifier_type: str = 'auto',
    link_identifier: Optional[str] = None,
    link_type: Optional[str] = None,
    group_ids: Optional[list[str]] = None,
) -> dict:
    """Resolved_Component hub: link and lookup component identifiers (IPN/MPN/SKU/shorthand).

    Lookup: call with just `identifier` — returns hub + all linked IDs.
    Link: call with `identifier` + `link_identifier` + `link_type` — adds new identifier to hub.
    Create: first call with a new identifier creates the hub automatically.

    identifier_type options: 'IPN', 'MPN', 'SKU', 'shorthand', 'description', 'auto'
    link_type options: same as identifier_type
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        client = cast(Graphiti, graphiti_client)
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )
        group_id = effective_group_ids[0] if effective_group_ids else None
        group_filter = 'AND h.group_id = $group_id' if group_id else ''
        params: dict = {'identifier': identifier}
        if group_id:
            params['group_id'] = group_id

        # Auto-detect identifier type
        import re as _re
        def detect_type(s: str) -> str:
            if _re.match(r'^[A-Z]{2,5}-\d{4,}$', s):
                return 'IPN'
            if _re.match(r'^[A-Z]{2,6}\d[A-Z0-9]{3,}', s):
                return 'MPN'
            if _re.match(r'^\d{6,}$', s):
                return 'SKU'
            if any(k in s.lower() for k in ['cap', 'res', 'ind', 'nf', 'pf', 'uf', 'ohm', 'mh', '0402', '0603', '0805']):
                return 'shorthand'
            return 'description'

        id_type = identifier_type if identifier_type != 'auto' else detect_type(identifier)

        # Find existing hub via any IDENTIFIES edge pointing to this identifier
        result = await client.driver.client.execute_query(
            f'MATCH (h:ResolvedComponent)-[r:IDENTIFIES]->(i:ComponentIdentifier) '
            f'WHERE i.value = $identifier {group_filter} '
            'RETURN h.uuid AS hub_uuid, h.name AS hub_name, h.group_id AS group_id LIMIT 1',
            parameters_=params,
        )

        if not result.records:
            # Also try finding hub by name directly
            result2 = await client.driver.client.execute_query(
                f'MATCH (h:ResolvedComponent) WHERE h.name = $identifier {group_filter} '
                'RETURN h.uuid AS hub_uuid, h.name AS hub_name, h.group_id AS group_id LIMIT 1',
                parameters_=params,
            )
            if result2.records:
                result = result2

        if not result.records:
            # Create new hub + identifier node
            hub_uuid = str(uuid.uuid4())
            id_uuid = str(uuid.uuid4())
            create_params: dict = {
                'hub_uuid': hub_uuid,
                'hub_name': identifier,
                'id_uuid': id_uuid,
                'id_value': identifier,
                'id_type': id_type,
            }
            if group_id:
                create_params['group_id'] = group_id

            gid_prop = 'group_id: $group_id,' if group_id else ''
            await client.driver.client.execute_query(
                f'CREATE (h:ResolvedComponent {{uuid: $hub_uuid, name: $hub_name, {gid_prop} created_at: datetime()}})'
                f'-[:IDENTIFIES {{type: $id_type, created_at: datetime()}}]->'
                f'(i:ComponentIdentifier {{uuid: $id_uuid, value: $id_value, type: $id_type, {gid_prop} created_at: datetime()}})',
                parameters_=create_params,
            )
            hub_uuid_val = hub_uuid
            hub_name_val = identifier
            created = True
        else:
            rec = result.records[0]
            hub_uuid_val = rec['hub_uuid']
            hub_name_val = rec['hub_name']
            created = False

        # Link additional identifier if requested
        linked = None
        if link_identifier and link_type:
            ltype = link_type if link_type != 'auto' else detect_type(link_identifier)
            # Check not already linked
            existing = await client.driver.client.execute_query(
                'MATCH (h:ResolvedComponent {uuid: $hub_uuid})-[:IDENTIFIES]->(i:ComponentIdentifier) '
                'WHERE i.value = $val RETURN i.uuid LIMIT 1',
                parameters_={'hub_uuid': hub_uuid_val, 'val': link_identifier},
            )
            if not existing.records:
                li_uuid = str(uuid.uuid4())
                lparams: dict = {
                    'hub_uuid': hub_uuid_val,
                    'li_uuid': li_uuid,
                    'li_value': link_identifier,
                    'li_type': ltype,
                }
                if group_id:
                    lparams['group_id'] = group_id
                gid_prop2 = 'group_id: $group_id,' if group_id else ''
                await client.driver.client.execute_query(
                    f'MATCH (h:ResolvedComponent {{uuid: $hub_uuid}}) '
                    f'CREATE (h)-[:IDENTIFIES {{type: $li_type, created_at: datetime()}}]->'
                    f'(i:ComponentIdentifier {{uuid: $li_uuid, value: $li_value, type: $li_type, {gid_prop2} created_at: datetime()}})',
                    parameters_=lparams,
                )
                linked = {'value': link_identifier, 'type': ltype}

        # Fetch all identifiers for this hub
        all_ids = await client.driver.client.execute_query(
            'MATCH (h:ResolvedComponent {uuid: $hub_uuid})-[r:IDENTIFIES]->(i:ComponentIdentifier) '
            'RETURN i.value AS value, i.type AS type ORDER BY i.type',
            parameters_={'hub_uuid': hub_uuid_val},
        )
        identifiers = [{'value': r['value'], 'type': r['type']} for r in all_ids.records]

        return {
            'hub_uuid': hub_uuid_val,
            'hub_name': hub_name_val,
            'created': created,
            'linked': linked,
            'identifiers': identifiers,
            'identifier_count': len(identifiers),
        }
    except Exception as e:
        logger.error(f'Error in memory_resolve_component: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_merge_contacts(
    canonical_name: str,
    aliases: list[str],
    group_ids: Optional[list[str]] = None,
) -> dict:
    """Merge duplicate Contact entities into a canonical node, preserving all edges.

    canonical_name: the authoritative name to keep (e.g. "David Smith, Texas Instruments")
    aliases: list of duplicate names to merge into canonical (e.g. ["Dave from TI", "Dave Smith"])

    Non-destructive: all edges from alias nodes are reattached to canonical. Alias nodes deleted.
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        client = cast(Graphiti, graphiti_client)
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )
        group_id = effective_group_ids[0] if effective_group_ids else None
        group_filter = 'AND n.group_id = $group_id' if group_id else ''

        # Find or create canonical node
        cparams: dict = {'name': canonical_name}
        if group_id:
            cparams['group_id'] = group_id
        canon_result = await client.driver.client.execute_query(
            f'MATCH (n:Entity) WHERE n.name = $name {group_filter} RETURN n.uuid AS uuid LIMIT 1',
            parameters_=cparams,
        )
        if not canon_result.records:
            return {'error': f'Canonical entity "{canonical_name}" not found in graph. Create it first via add_episode.'}

        canon_uuid = canon_result.records[0]['uuid']
        merged = []
        skipped = []

        for alias in aliases:
            aparams: dict = {'name': alias}
            if group_id:
                aparams['group_id'] = group_id
            # Find alias node (exact then fuzzy)
            alias_result = await client.driver.client.execute_query(
                f'MATCH (n:Entity) WHERE n.name = $name {group_filter} RETURN n.uuid AS uuid LIMIT 1',
                parameters_=aparams,
            )
            if not alias_result.records:
                fuzzy_result = await client.driver.client.execute_query(
                    f'MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($name) {group_filter} '
                    'RETURN n.uuid AS uuid, n.name AS name LIMIT 1',
                    parameters_=aparams,
                )
                if not fuzzy_result.records:
                    skipped.append({'alias': alias, 'reason': 'not found'})
                    continue
                alias_result = fuzzy_result

            alias_uuid = alias_result.records[0]['uuid']
            if alias_uuid == canon_uuid:
                skipped.append({'alias': alias, 'reason': 'same as canonical'})
                continue

            # Re-point all outgoing edges from alias → canonical
            await client.driver.client.execute_query(
                'MATCH ()-[r:RELATES_TO]->() WHERE r.source_node_uuid = $alias_uuid '
                'SET r.source_node_uuid = $canon_uuid',
                parameters_={'alias_uuid': alias_uuid, 'canon_uuid': canon_uuid},
            )
            # Re-point all incoming edges to alias → canonical
            await client.driver.client.execute_query(
                'MATCH ()-[r:RELATES_TO]->() WHERE r.target_node_uuid = $alias_uuid '
                'SET r.target_node_uuid = $canon_uuid',
                parameters_={'alias_uuid': alias_uuid, 'canon_uuid': canon_uuid},
            )
            # Store alias name on canonical node
            await client.driver.client.execute_query(
                'MATCH (n:Entity {uuid: $canon_uuid}) '
                'SET n.aliases = coalesce(n.aliases, []) + [$alias_name]',
                parameters_={'canon_uuid': canon_uuid, 'alias_name': alias},
            )
            # Delete alias node
            await client.driver.client.execute_query(
                'MATCH (n:Entity {uuid: $uuid}) DETACH DELETE n',
                parameters_={'uuid': alias_uuid},
            )
            merged.append(alias)

        return {
            'canonical': canonical_name,
            'canonical_uuid': canon_uuid,
            'merged': merged,
            'skipped': skipped,
            'merge_count': len(merged),
        }
    except Exception as e:
        logger.error(f'Error in memory_merge_contacts: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_rename_group(
    old_group_id: str,
    new_group_id: str,
    merge_if_exists: bool = False,
    dry_run: bool = False,
) -> dict:
    """Rename or merge a group_id across all nodes and edges in the graph.

    Updates `group_id` property on every Entity, Episodic, Community, and SleepDigest node,
    plus every RELATES_TO/MENTIONS/HAS_MEMBER edge that carries a group_id.

    Args:
        old_group_id: The existing group_id to migrate from.
        new_group_id: The target group_id. If it already contains data, behavior depends on `merge_if_exists`.
        merge_if_exists: If False (default) and `new_group_id` already exists in the graph,
            the call is rejected. Set True to explicitly merge old_group_id INTO new_group_id.
        dry_run: If True, only count what would be changed and return — no writes.

    Returns counts per node label and edge type. Safe to re-run (idempotent once migrated).
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    if not old_group_id or not new_group_id:
        return {'error': 'old_group_id and new_group_id are both required and non-empty'}
    if old_group_id == new_group_id:
        return {'error': 'old_group_id and new_group_id are identical — nothing to do'}

    try:
        client = cast(Graphiti, graphiti_client)

        # Pre-flight: count what's in old group
        old_nodes_q = await client.driver.client.execute_query(
            'MATCH (n) WHERE n.group_id = $g RETURN labels(n)[0] AS label, count(n) AS cnt',
            parameters_={'g': old_group_id},
        )
        old_node_counts = {rec['label']: rec['cnt'] for rec in old_nodes_q.records}
        old_total_nodes = sum(old_node_counts.values())

        if old_total_nodes == 0:
            return {'error': f'No nodes found with group_id="{old_group_id}". Nothing to migrate.'}

        old_edges_q = await client.driver.client.execute_query(
            'MATCH ()-[r]->() WHERE r.group_id = $g RETURN type(r) AS rel, count(r) AS cnt',
            parameters_={'g': old_group_id},
        )
        old_edge_counts = {rec['rel']: rec['cnt'] for rec in old_edges_q.records}
        old_total_edges = sum(old_edge_counts.values())

        # Pre-flight: check if target already has data
        existing_q = await client.driver.client.execute_query(
            'MATCH (n) WHERE n.group_id = $g RETURN count(n) AS cnt',
            parameters_={'g': new_group_id},
        )
        existing_target = existing_q.records[0]['cnt'] if existing_q.records else 0

        if existing_target > 0 and not merge_if_exists:
            return {
                'error': (
                    f'Target group_id "{new_group_id}" already contains {existing_target} nodes. '
                    f'Set merge_if_exists=True to explicitly merge "{old_group_id}" into it.'
                ),
                'old_group_node_counts': old_node_counts,
                'old_group_edge_counts': old_edge_counts,
                'existing_target_nodes': existing_target,
            }

        result: dict = {
            'old_group_id': old_group_id,
            'new_group_id': new_group_id,
            'merge': existing_target > 0,
            'existing_target_nodes_before': existing_target,
            'old_group_node_counts': old_node_counts,
            'old_group_edge_counts': old_edge_counts,
            'old_group_total_nodes': old_total_nodes,
            'old_group_total_edges': old_total_edges,
        }

        if dry_run:
            result['dry_run'] = True
            result['message'] = (
                f'DRY RUN. Would update group_id on {old_total_nodes} nodes + {old_total_edges} edges '
                f'from "{old_group_id}" to "{new_group_id}".'
            )
            return result

        # Execute: update nodes
        nodes_updated = await client.driver.client.execute_query(
            'MATCH (n) WHERE n.group_id = $old SET n.group_id = $new RETURN count(n) AS cnt',
            parameters_={'old': old_group_id, 'new': new_group_id},
        )
        n_nodes = nodes_updated.records[0]['cnt'] if nodes_updated.records else 0

        # Execute: update edges
        edges_updated = await client.driver.client.execute_query(
            'MATCH ()-[r]->() WHERE r.group_id = $old SET r.group_id = $new RETURN count(r) AS cnt',
            parameters_={'old': old_group_id, 'new': new_group_id},
        )
        n_edges = edges_updated.records[0]['cnt'] if edges_updated.records else 0

        result['dry_run'] = False
        result['nodes_updated'] = n_nodes
        result['edges_updated'] = n_edges
        result['message'] = (
            f'Migrated {n_nodes} nodes + {n_edges} edges from group_id "{old_group_id}" '
            f'to "{new_group_id}".'
            + (' (Merged into existing target.)' if existing_target > 0 else '')
        )
        return result
    except Exception as e:
        logger.error(f'Error in memory_rename_group: {e}')
        return {'error': str(e)}


@mcp.tool()
async def memory_update_source_ref(
    old_prefix: str,
    new_prefix: str,
    dry_run: bool = False,
) -> dict:
    """Bulk-update Episodic.source_ref when files move on disk.

    Replaces the leading `old_prefix` of every Episodic.source_ref with `new_prefix`.
    Designed for vault-restructure events (cleanup-vault skill, manual reorgs) where
    many episodes share the same path root and only the prefix has changed.

    Args:
        old_prefix: existing source_ref prefix to match (e.g. `file:///Users/x/Desktop/Malacca/Ziti/`).
        new_prefix: replacement prefix (e.g. `file:///Users/x/Desktop/Malacca/General/`).
        dry_run: if True, count matching episodes and return without modifying.

    Returns counts + sample of affected source_refs. Idempotent: re-running after a
    successful migration matches zero episodes (since prefix already replaced).
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    if not old_prefix or not new_prefix:
        return {'error': 'old_prefix and new_prefix are both required and non-empty'}
    if old_prefix == new_prefix:
        return {'error': 'old_prefix and new_prefix are identical — nothing to do'}

    try:
        client = cast(Graphiti, graphiti_client)

        # Pre-flight: count + sample matching episodes
        match_q = await client.driver.client.execute_query(
            'MATCH (e:Episodic) WHERE e.source_ref STARTS WITH $old '
            'RETURN count(e) AS cnt, collect(e.source_ref)[..5] AS sample',
            parameters_={'old': old_prefix},
        )
        n_match = match_q.records[0]['cnt'] if match_q.records else 0
        sample = match_q.records[0]['sample'] if match_q.records else []

        if n_match == 0:
            return {
                'matched': 0,
                'old_prefix': old_prefix,
                'new_prefix': new_prefix,
                'message': f'No episodes found with source_ref starting with "{old_prefix}". Nothing to update.',
            }

        result: dict = {
            'old_prefix': old_prefix,
            'new_prefix': new_prefix,
            'matched': n_match,
            'sample_old_refs': sample,
        }

        if dry_run:
            result['dry_run'] = True
            result['message'] = f'DRY RUN. Would rewrite source_ref on {n_match} episode(s).'
            return result

        # Execute bulk rewrite
        update_q = await client.driver.client.execute_query(
            'MATCH (e:Episodic) WHERE e.source_ref STARTS WITH $old '
            'WITH e, $new + substring(e.source_ref, size($old)) AS new_ref '
            'SET e.source_ref = new_ref '
            'RETURN count(e) AS cnt, collect(new_ref)[..5] AS sample',
            parameters_={'old': old_prefix, 'new': new_prefix},
        )
        n_updated = update_q.records[0]['cnt'] if update_q.records else 0
        new_sample = update_q.records[0]['sample'] if update_q.records else []

        result['dry_run'] = False
        result['updated'] = n_updated
        result['sample_new_refs'] = new_sample
        result['message'] = f'Rewrote source_ref on {n_updated} episode(s) from "{old_prefix}" to "{new_prefix}".'
        return result
    except Exception as e:
        logger.error(f'Error in memory_update_source_ref: {e}')
        return {'error': str(e)}


@mcp.tool()
async def delete_entity_edge(uuid: str) -> Union[SuccessResponse, ErrorResponse]:
    """Delete an entity edge from the Graphiti knowledge graph.

    Args:
        uuid: UUID of the entity edge to delete
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        # Get the entity edge by UUID
        entity_edge = await EntityEdge.get_by_uuid(client.driver, uuid)
        # Delete the edge using its delete method
        await entity_edge.delete(client.driver)
        return {'message': f'Entity edge with UUID {uuid} deleted successfully'}
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error deleting entity edge: {error_msg}')
        return {'error': f'Error deleting entity edge: {error_msg}'}


@mcp.tool()
async def delete_episode(uuid: str) -> Union[SuccessResponse, ErrorResponse]:
    """Delete an episode from the Graphiti knowledge graph.

    Args:
        uuid: UUID of the episode to delete
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        # Get the episodic node by UUID - EpisodicNode is already imported at the top
        episodic_node = await EpisodicNode.get_by_uuid(client.driver, uuid)
        # Delete the node using its delete method
        await episodic_node.delete(client.driver)
        return {'message': f'Episode with UUID {uuid} deleted successfully'}
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error deleting episode: {error_msg}')
        return {'error': f'Error deleting episode: {error_msg}'}


@mcp.tool()
async def get_entity_edge(uuid: str) -> Union[dict[str, Any], ErrorResponse]:
    """Get an entity edge from the Graphiti knowledge graph by its UUID.

    Args:
        uuid: UUID of the entity edge to retrieve
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        # Get the entity edge directly using the EntityEdge class method
        entity_edge = await EntityEdge.get_by_uuid(client.driver, uuid)

        # Use the format_fact_result function to serialize the edge
        # Return the Python dict directly - MCP will handle serialization
        return format_fact_result(entity_edge)
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error getting entity edge: {error_msg}')
        return {'error': f'Error getting entity edge: {error_msg}'}


@mcp.tool()
async def get_episodes(
    group_id: Optional[str] = None, last_n: int = 10
) -> Union[list[dict[str, Any]], EpisodeSearchResponse, ErrorResponse]:
    """Get the most recent episodes for a specific group.

    Args:
        group_id: ID of the group to retrieve episodes from. If not provided, uses the default group_id.
        last_n: Number of most recent episodes to retrieve (default: 10)
    """
    global graphiti_client

    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        # Use the provided group_id or fall back to the default from config
        effective_group_id = group_id if group_id is not None else config.group_id

        if not isinstance(effective_group_id, str):
            return {'error': 'Group ID must be a string'}

        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        episodes = await client.retrieve_episodes(
            group_ids=[effective_group_id], last_n=last_n, reference_time=datetime.now(timezone.utc)
        )

        if not episodes:
            return {'message': f'No episodes found for group {effective_group_id}', 'episodes': []}

        # Use Pydantic's model_dump method for EpisodicNode serialization
        ep_uuids = [ep.uuid for ep in episodes if ep.uuid]
        source_refs = await _fetch_source_refs(client, ep_uuids)
        formatted_episodes = []
        for episode in episodes:
            d = episode.model_dump(mode='json')
            if episode.uuid in source_refs:
                d['source_ref'] = source_refs[episode.uuid]
            formatted_episodes.append(d)

        # Return the Python list directly - MCP will handle serialization
        return formatted_episodes
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error getting episodes: {error_msg}')
        return {'error': f'Error getting episodes: {error_msg}'}


# Global variable to store the unique code for the current session
graph_clear_auth_code = str(uuid.uuid4())[:8]

@mcp.tool()
async def clear_graph(auth: str = None) -> Union[SuccessResponse, ErrorResponse]:
    """Clear all data from the Graphiti knowledge graph and rebuild indices.
    
    CAUTION: This is a destructive operation that will permanently delete ALL data in the graph.
    Before using this tool, you MUST first ask the user for explicit permission and authenticate.
    
    To authorize this action:
    1. First call this function without the auth parameter to get the unique authorization code
    2. Ask the user to explicitly confirm they want to delete ALL graph data
    3. Call the function again with the auth parameter set to BOTH the authorization code AND "DELETE_THIS_GRAPH"
       (Example: if code is "a1b2c3d4", auth should be "a1b2c3d4_DELETE_THIS_GRAPH")
    
    Args:
        auth: Authentication string that must include the unique code plus "_DELETE_THIS_GRAPH"
    """
    global graphiti_client, graph_clear_auth_code
    
    # Check if the current group ID is the root group ID
    root_group_id = os.environ.get('MCP_ROOT_GROUP_ID', 'root')
    current_group_id = config.group_id
    
    if current_group_id != root_group_id:
        return {
            'error': f"PERMISSION DENIED: Graph clearing operations are restricted to the root group ID. "
                    f"Current group ID: '{current_group_id}', required root group ID: '{root_group_id}'."
        }
    
    # Step 1: If no auth provided, return error with the current auth code
    if auth is None:
        return {
            'error': f"AUTHENTICATION REQUIRED: To clear the graph, you must first request permission from the user. "
                    f"Then call this function again with auth parameter set to '{graph_clear_auth_code}_DELETE_THIS_GRAPH'."
        }

    # Step 2: Validate the provided auth string
    expected_auth = f"{graph_clear_auth_code}_DELETE_THIS_GRAPH"
    if auth != expected_auth:
        # Generate a new code for security (prevents brute force attempts)
        graph_clear_auth_code = str(uuid.uuid4())[:8]
        return {
            'error': f"INVALID AUTHENTICATION: Authorization failed. A new authorization code has been generated. "
                    f"To clear the graph, first request permission from the user, then call this function again "
                    f"with auth parameter set to '{graph_clear_auth_code}_DELETE_THIS_GRAPH'."
        }

    # If we get here, authentication was successful
    if graphiti_client is None:
        return {'error': 'Graphiti client not initialized'}

    try:
        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        # Log the authorized graph clear operation
        logger.warning(f"AUTHORIZED GRAPH CLEAR: Clearing all data from the graph with authorization '{auth}'")
        
        # clear_data is already imported at the top
        await clear_data(client.driver)
        await client.build_indices_and_constraints()
        
        # Generate a new code after successful operation for future security
        graph_clear_auth_code = str(uuid.uuid4())[:8]
        
        return {'message': 'Graph cleared successfully and indices rebuilt. All data has been deleted.'}
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error clearing graph: {error_msg}')
        return {'error': f'Error clearing graph: {error_msg}'}


@mcp.resource('http://graphiti/status')
async def get_status() -> StatusResponse:
    """Get the status of the Graphiti MCP server and Neo4j connection."""
    global graphiti_client

    if graphiti_client is None:
        return {'status': 'error', 'message': 'Graphiti client not initialized'}

    try:
        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        # Test Neo4j connection
        await client.driver.verify_connectivity()
        return {'status': 'ok', 'message': 'Graphiti MCP server is running and connected to Neo4j'}
    except Exception as e:
        error_msg = str(e)
        logger.error(f'Error checking Neo4j connection: {error_msg}')
        return {
            'status': 'error',
            'message': f'Graphiti MCP server is running but Neo4j connection failed: {error_msg}',
        }


def create_llm_client(
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    small_model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> LLMClient:
    """Create an OpenAI LLM client.

    Args:
        api_key: API key for the OpenAI service
        model: Model name to use
        small_model: Model name for small/simple prompts (defaults to main model
            since LogiQ has no nano variant and rejects graphiti's gpt-4.1-nano default)
        base_url: Override OpenAI base URL (e.g. LogiQ gateway)

    Returns:
        An instance of the OpenAI LLM client
    """
    llm_config = LLMConfig(api_key=api_key)
    if model:
        llm_config.model = model
    # Reuse main model for small calls if no explicit override — prevents falling
    # back to graphiti's gpt-4.1-nano default which LogiQ rejects with HTTP 400
    llm_config.small_model = small_model or model
    if base_url:
        llm_config.base_url = base_url
    return OpenAIClient(config=llm_config)


async def initialize_server() -> MCPConfig:
    """Initialize the Graphiti server with the specified LLM client."""
    global config

    parser = argparse.ArgumentParser(
        description='Run the Graphiti MCP server with optional LLM client'
    )
    parser.add_argument(
        '--group-id',
        help='Namespace for the graph. This is an arbitrary string used to organize related data. '
        'If not provided, a random UUID will be generated.',
    )
    parser.add_argument(
        '--transport',
        choices=['sse', 'stdio'],
        default='sse',
        help='Transport to use for communication with the client. (default: sse)',
    )
    # OpenAI is the only supported LLM client
    parser.add_argument('--model', help='Model name to use with the LLM client')
    parser.add_argument('--destroy-graph', action='store_true', help='Destroy all Graphiti graphs')
    parser.add_argument(
        '--use-custom-entities',
        action='store_true',
        help='Enable entity extraction using the predefined ENTITIES',
    )
    # Add argument for specifying entities
    # --- MODIFIED: --entities now takes a comma-separated string for subdir selection ---
    parser.add_argument(
        '--entities',
        type=str,
        default="", # Default to empty string, meaning load all
        help='Comma-separated list of entity subdirectories (relative to --entities-dir) to load. '
             'If empty, all entities in --entities-dir are loaded.'
    )
    # --- End Modification ---
    # Add argument for custom entity directory
    parser.add_argument(
        '--entities-dir',
        help='Directory containing custom entity modules to load'
    )
    # Add argument for log level
    parser.add_argument(
        '--log-level',
        choices=['debug', 'info', 'warn', 'error', 'fatal'],
        default=os.environ.get('GRAPHITI_LOG_LEVEL', 'info').lower(),  # Default to ENV or 'info'
        help='Set the logging level.'
    )
    # --- NEW: Argument to control loading of root/base entities ---
    parser.add_argument(
        '--include-root-entities',
        type=str, # Read as string "true" or "false" from env var
        default="true", # Default to including root entities
        help='Set to "false" to prevent loading entities from the root /app/entities directory.'
    )
    # --- End NEW ---

    args = parser.parse_args()

    # Reconfigure logging based on final argument
    configure_logging(args.log_level)
    logger.info(f"Final effective logging level: {logging.getLevelName(log_level)}")

    # Set the group_id from CLI argument or generate a random one
    if args.group_id:
        config.group_id = args.group_id
        logger.info(f'Using provided group_id: {config.group_id}')
    else:
        config.group_id = f'graph_{uuid.uuid4().hex[:8]}'
        logger.info(f'Generated random group_id: {config.group_id}')

    # Define the expected path for base entities within the container
    container_base_entity_dir = "/app/entities"
    
    # --- MODIFIED: Conditionally load base entities based on --include-root-entities ---
    # Convert the string argument to boolean (case-insensitive comparison to "true")
    should_include_root = args.include_root_entities.lower() == "true"

    if should_include_root:
        if os.path.exists(container_base_entity_dir) and os.path.isdir(container_base_entity_dir):
            logger.info(f'Loading root entities from: {container_base_entity_dir}')
            load_entities_from_directory(container_base_entity_dir, "") # Load all from root
        else:
            logger.warning(f"Root entities directory specified but not found at: {container_base_entity_dir}")
    else:
        logger.info("Skipping loading of root entities based on --include-root-entities=false.")
    # --- End Modification ---
    
    # Load project-specific entities if directory is specified and different from base
    if args.entities_dir:
        # Resolve paths to handle potential symlinks or relative paths inside container
        abs_project_dir = os.path.abspath(args.entities_dir)
        abs_base_dir = os.path.abspath(container_base_entity_dir)
        
        if abs_project_dir != abs_base_dir:
            if os.path.exists(abs_project_dir) and os.path.isdir(abs_project_dir):
                logger.info(f'Loading project-specific entities from: {abs_project_dir}')
                # --- MODIFIED: Pass the entity selection spec from args ---
                load_entities_from_directory(abs_project_dir, args.entities)
            else:
                logger.warning(f"Project entities directory not found or not a directory: {abs_project_dir}")
        else:
            logger.info(f"Project entity directory '{args.entities_dir}' is the same as base, skipping redundant load.")

    # Set use_custom_entities flag if specified
    if args.use_custom_entities:
        config.use_custom_entities = True
        logger.info('Entity extraction enabled using predefined ENTITIES')
    else:
        logger.info('Entity extraction disabled (no custom entities will be used)')
        
    # --- REMOVED: Old logic for storing --entities list in config.entity_subset ---
    # This is now handled directly by the load_entities_from_directory function
    # based on the comma-separated string passed via args.entities.
    # --- End Removal ---

    # Log all registered entities after initialization
    logger.info(f"All registered entities after initialization: {len(get_entities())}")
    for entity_name in get_entities().keys():
        logger.info(f"  - Available entity: {entity_name}")

    llm_client = None

    # Create OpenAI client if model is specified or if OPENAI_API_KEY is available
    if args.model or config.openai_api_key:
        # Precedence: --model CLI flag > MODEL_NAME env (already in config) > DEFAULT_LLM_MODEL.
        # Bug pre-2026-04-22: this line unconditionally overwrote config.model_name even when
        # MODEL_NAME was set via env, causing requests to fall back to DEFAULT_LLM_MODEL.
        if args.model:
            config.model_name = args.model
        elif not config.model_name:
            config.model_name = DEFAULT_LLM_MODEL

        # Create the OpenAI client. Pass base_url + small_model so requests hit
        # the right gateway and don't fall back to graphiti's nano default.
        llm_client = create_llm_client(
            api_key=config.openai_api_key,
            model=config.model_name,
            small_model=config.small_model_name or config.model_name,
            base_url=config.openai_base_url,
        )

    # Initialize Graphiti with the specified LLM client
    await initialize_graphiti(llm_client, destroy_graph=args.destroy_graph)

    return MCPConfig(transport=args.transport)


async def run_mcp_server():
    """Run the MCP server in the current event loop."""
    # Initialize the server
    mcp_config = await initialize_server()

    # Run the server with stdio transport for MCP in the same event loop
    logger.info(f'Starting MCP server with transport: {mcp_config.transport}')
    if mcp_config.transport == 'stdio':
        await mcp.run_stdio_async()
    elif mcp_config.transport == 'sse':
        logger.info(
            f'Running MCP server with SSE transport on {mcp.settings.host}:{mcp.settings.port}'
        )
        await mcp.run_sse_async()


def main():
    """Main function to run the Graphiti MCP server."""
    try:
        # Run everything in a single event loop
        asyncio.run(run_mcp_server())
    except Exception as e:
        logger.error(f'Error initializing Graphiti MCP server: {str(e)}')
        raise


# --- NEW: Helper function for robust module loading ---
def _load_and_register_entity_module(file_path: Path) -> None:
    """Loads a single Python file, finds, and registers entity classes."""
    module_name = file_path.stem
    full_module_path = str(file_path.absolute())
    
    try:
        # Dynamically import the module
        spec = importlib.util.spec_from_file_location(module_name, full_module_path)
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            # Add module to sys.modules BEFORE exec_module to handle circular imports if any
            # sys.modules[module_name] = module # Consider if needed, might complicate things
            spec.loader.exec_module(module)
            
            entities_registered = 0
            # Look for BaseModel classes in the module
            for attribute_name in dir(module):
                attribute = getattr(module, attribute_name)
                
                # Check if it's a class, a subclass of BaseModel, not BaseModel itself, and has a docstring
                if (isinstance(attribute, type) and
                    issubclass(attribute, BaseModel) and
                    attribute != BaseModel and
                    attribute.__doc__):
                    
                    # Register the entity
                    register_entity(attribute_name, attribute)
                    entities_registered += 1
                    logger.debug(f"Auto-registered entity: {attribute_name} from {file_path.name}")
            
            if entities_registered > 0:
                 logger.info(f"Successfully loaded module: {file_path.name} (registered {entities_registered} entities)")
            # else:
            #      logger.debug(f"Loaded module {file_path.name}, but found no entities to register.")

    except Exception as e:
        logger.error(f"Error loading entity module {file_path.name} ({full_module_path}): {str(e)}", exc_info=True)
        # Continue loading other modules

# --- NEW: Helper function for recursive loading ---
def _load_modules_recursive(base_dir: Path) -> None:
    """Recursively finds and loads Python entity modules from a base directory."""
    logger.info(f"Recursively loading entities from: {base_dir}")
    # Register base_dir as a Python package in sys.modules so that cross-file
    # imports like `from entities.common import X` resolve correctly when individual
    # files are loaded via spec_from_file_location (which doesn't set up the package).
    pkg_name = base_dir.name
    parent_dir = str(base_dir.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    # Bootstrap the package namespace and load all .py files as submodules first
    if pkg_name not in sys.modules:
        init_path = base_dir / '__init__.py'
        if init_path.exists():
            pkg_spec = importlib.util.spec_from_file_location(pkg_name, str(init_path),
                submodule_search_locations=[str(base_dir)])
            if pkg_spec and pkg_spec.loader:
                pkg_module = importlib.util.module_from_spec(pkg_spec)
                pkg_module.__path__ = [str(base_dir)]
                pkg_module.__package__ = pkg_name
                sys.modules[pkg_name] = pkg_module
                pkg_spec.loader.exec_module(pkg_module)
    # Pre-load all .py files as package submodules so cross-file imports resolve
    for pre_path in base_dir.glob('*.py'):
        if pre_path.name.startswith('__'):
            continue
        sub_name = f"{pkg_name}.{pre_path.stem}"
        if sub_name not in sys.modules:
            pre_spec = importlib.util.spec_from_file_location(sub_name, str(pre_path))
            if pre_spec and pre_spec.loader:
                pre_mod = importlib.util.module_from_spec(pre_spec)
                pre_mod.__package__ = pkg_name
                sys.modules[sub_name] = pre_mod
                try:
                    pre_spec.loader.exec_module(pre_mod)
                except Exception as e:
                    logger.debug(f"Pre-load {sub_name}: {e}")
    python_files_found = 0
    for file_path in base_dir.rglob('*.py'):
        if file_path.name.startswith('__'):
            continue  # Skip __init__.py etc.
        python_files_found += 1
        _load_and_register_entity_module(file_path)
    if python_files_found == 0:
        logger.warning(f"No Python files found for entity loading in {base_dir}")


# --- MODIFIED: Main loading function now handles selection spec ---
def load_entities_from_directory(directory_path: str, subdir_selection_spec: str = "") -> None:
    """Load Python entity modules from a directory, optionally filtering by subdirectories.

    If subdir_selection_spec is empty, loads all entities recursively from directory_path.
    If subdir_selection_spec is provided (comma-separated subdir names), loads entities
    recursively only from those specific subdirectories within directory_path.

    Args:
        directory_path: Base path to the directory containing entity modules/subdirectories.
        subdir_selection_spec: Comma-separated string of subdirectory names to load, or empty to load all.
    """
    logger.info(f"Loading entities from base directory: {directory_path} with selection spec: '{subdir_selection_spec or 'ALL'}'")
    base_directory = Path(directory_path)
    if not base_directory.exists() or not base_directory.is_dir():
        logger.warning(f"Base entities directory '{directory_path}' does not exist or is not a directory. Skipping load.")
        return

    if not subdir_selection_spec:
        # Load all recursively from the base directory
        _load_modules_recursive(base_directory)
    else:
        # Load only specified subdirectories
        selected_subdirs = [subdir.strip() for subdir in subdir_selection_spec.split(',') if subdir.strip()]
        logger.info(f"Selectively loading entities from subdirectories: {selected_subdirs}")

        if not selected_subdirs:
             logger.warning(f"Empty or invalid subdir selection spec provided: '{subdir_selection_spec}'. No specific subdirectories will be loaded.")
             return

        for subdir_name in selected_subdirs:
            target_dir = base_directory / subdir_name
            if target_dir.exists() and target_dir.is_dir():
                _load_modules_recursive(target_dir)
            else:
                logger.warning(f"Specified entity subdirectory '{target_dir}' does not exist or is not a directory. Skipping.")
            # --- Commented out: Logic for loading specific files ---
            # elif target_dir.exists() and target_dir.is_file() and target_dir.suffix == '.py':
            #     logger.info(f"Loading specific entity file: {target_dir}")
            #     _load_and_register_entity_module(target_dir)
            # else:
            #     logger.warning(f"Specified entity path '{target_dir}' is not a directory or a Python file. Skipping.")
            # --- End Comment ---

    # Log total registered entities after attempting load for this directory path
    final_count = len(get_entities())
    logger.info(f"Finished loading entities for path '{directory_path}'. Total registered entities: {final_count}")
    if final_count > 0:
        logger.debug(f"Currently registered entities: {list(get_entities().keys())}")


if __name__ == '__main__':
    main()
