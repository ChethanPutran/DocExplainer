"""Conversations about a document: sessions, history, notes and summaries."""
from .service import ChatError, ChatService
from .store import ChatWatcher, Message, Note, Said, Session, SqliteChatStore

__all__ = ["ChatService", "ChatError", "SqliteChatStore", "Session", "Message", "Note", "Said", "ChatWatcher"]
