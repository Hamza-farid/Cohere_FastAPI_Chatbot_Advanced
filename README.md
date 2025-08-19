# Cohere FastAPI Chatbot with Weather, Structured JSON, and RAG

This project is a complete AI-powered chatbot built with **Cohere**, **FastAPI**, and **PostgreSQL with pgvector**.  
It supports structured JSON responses, intelligent routing, weather integration, and Retrieval-Augmented Generation (RAG).

## Features
- FastAPI backend for chatbot interaction
- Cohere Command-R model for conversation
- PostgreSQL + pgvector for semantic search
- Automatic file-change detection and embedding reload
- Stores chat history in PostgreSQL
- Weather integration using OpenWeather API
- Intelligent function routing (weather vs. general Q&A)
- Structured JSON output for easy frontend parsing
- Logging and error handling for production testing

## Requirements
- Python 3.9+
- PostgreSQL with pgvector extension
- Cohere API key
- OpenWeather API key
