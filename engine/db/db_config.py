"""
Database configuration for Bayesian Knowledge Graph Update System.
"""

import os
from typing import Dict
import psycopg2
from psycopg2.pool import SimpleConnectionPool
from contextlib import contextmanager
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), '.env')
load_dotenv(env_path)

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': int(os.getenv('DB_PORT', '5433')),
    'database': os.getenv('DB_NAME', 'dcmkg'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', ''),
}

# Connection pool (min 1, max 10 connections)
_connection_pool = None


def initialize_pool(min_conn=1, max_conn=10):
    """Initialize the connection pool."""
    global _connection_pool
    if _connection_pool is None:
        _connection_pool = SimpleConnectionPool(
            min_conn,
            max_conn,
            **DB_CONFIG
        )
    return _connection_pool


def get_pool():
    """Get the connection pool, initializing if necessary."""
    if _connection_pool is None:
        initialize_pool()
    return _connection_pool


@contextmanager
def get_connection():
    """
    Context manager for database connections.

    Usage:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM concepts LIMIT 1")
            result = cursor.fetchone()
    """
    pool = get_pool()
    conn = pool.getconn()
    try:
        yield conn
    finally:
        pool.putconn(conn)


@contextmanager
def get_cursor(commit=True):
    """
    Context manager for database cursor with automatic commit/rollback.

    Args:
        commit: Whether to commit on success (default True)

    Usage:
        with get_cursor() as cursor:
            cursor.execute("INSERT INTO concepts ...")
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            yield cursor
            if commit:
                conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cursor.close()


def test_connection():
    """Test database connection and return server version."""
    try:
        with get_cursor(commit=False) as cursor:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()[0]
            return True, version
    except Exception as e:
        return False, str(e)


def execute_schema(schema_file_path: str):
    """
    Execute SQL schema file.

    Args:
        schema_file_path: Path to .sql file
    """
    with open(schema_file_path, 'r') as f:
        schema_sql = f.read()

    with get_cursor() as cursor:
        cursor.execute(schema_sql)

    print(f"Schema executed successfully from {schema_file_path}")


def close_pool():
    """Close all connections in the pool."""
    global _connection_pool
    if _connection_pool is not None:
        _connection_pool.closeall()
        _connection_pool = None


if __name__ == '__main__':
    # Test connection
    success, message = test_connection()
    if success:
        print(f"✓ Database connection successful")
        print(f"  Server: {message}")
    else:
        print(f"✗ Database connection failed: {message}")
