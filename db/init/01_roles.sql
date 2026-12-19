-- Create a dedicated read-only role for safe cardinality inference.
-- Runs automatically on first Docker container start; also idempotently applied by `lca.db.setup`.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'imdb_ro') THEN
        CREATE ROLE imdb_ro LOGIN PASSWORD 'imdb_ro';
    END IF;
END
$$;

ALTER ROLE imdb_ro SET default_transaction_read_only = on;
GRANT CONNECT ON DATABASE imdb TO imdb_ro;
GRANT USAGE ON SCHEMA public TO imdb_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO imdb_ro;
